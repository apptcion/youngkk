import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { createInterface } from "node:readline";
import { openDb } from "./src/db.mjs";
import { createApp } from "./src/api.mjs";
import { refreshNews } from "./src/collector.mjs";
import { BACK_DIR, PORT, REFRESH_INTERVAL_MS, REFRESH_INTERVAL_MINUTES } from "./src/config.mjs";

type ModelReply = { id: number; result?: string[]; error?: string };

class KeywordModelWorker {
  child;
  nextId = 1;
  pending = new Map();
  failure: Error | null = null;
  stderr = "";

  constructor() {
    const python = process.env.PYTHON || [
      path.join(BACK_DIR, ".venv", "Scripts", "python.exe"),
      path.join(BACK_DIR, ".venv", "bin", "python")
    ].find(fs.existsSync) || "python";
    const scriptPath = path.join(BACK_DIR, "fasttext", "model.py");
    this.child = spawn(python, [scriptPath], { cwd: BACK_DIR, windowsHide: true });

    const lines = createInterface({ input: this.child.stdout });
    lines.on("line", (line) => {
      let message: ModelReply;
      try {
        message = JSON.parse(line) as ModelReply;
      } catch {
        this.fail(new Error(`Python model returned invalid JSON: ${line.slice(0, 200)}`));
        return;
      }
      const pending = this.pending.get(message.id);
      if (!pending) return;
      this.pending.delete(message.id);
      if (message.error) pending.reject(new Error(message.error));
      else if (message.result) pending.resolve(message.result);
      else pending.reject(new Error("Python model returned an empty result"));
    });

    this.child.stderr.setEncoding("utf8").on("data", (chunk) => {
      this.stderr = `${this.stderr}${chunk}`.slice(-4000);
    });
    this.child.once("error", (error) => this.fail(error));
    this.child.once("exit", (code, signal) => {
      const details = this.stderr.trim();
      this.fail(new Error(details || `Python model worker exited (${code ?? signal})`));
    });
  }

  representativeWords(words: string[]): Promise<string[]> {
    if (this.failure) return Promise.reject(this.failure);
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      try {
        this.child.stdin.write(`${JSON.stringify({ id, words })}\n`, (error) => {
          if (error) {
            this.pending.delete(id);
            reject(error);
          }
        });
      } catch (error) {
        this.pending.delete(id);
        reject(error);
      }
    });
  }

  fail(error: Error) {
    if (this.failure) return;
    this.failure = error;
    for (const pending of this.pending.values()) pending.reject(error);
    this.pending.clear();
  }

  async close() {
    if (this.child.exitCode !== null || this.child.signalCode !== null) return;
    if (this.child.stdin.destroyed) return;
    this.child.stdin.end();
    await new Promise<void>((resolve) => {
      const timer = setTimeout(() => {
        this.child.kill();
        resolve();
      }, 2000);
      timer.unref();
      this.child.once("exit", () => {
        clearTimeout(timer);
        resolve();
      });
    });
  }
}

const db = openDb();
const keywordModel = new KeywordModelWorker();
const app = createApp(db, {
  getRepresentativeWords: (words: string[]) => keywordModel.representativeWords(words)
});
const server = app.listen(PORT, () => {
  console.log(`SBS News Trend API: http://localhost:${PORT}`);
  console.log(`SQLite: ${db.prepare("PRAGMA database_list").get()?.file || "unknown"}`);
  console.log(`Collector interval: ${REFRESH_INTERVAL_MINUTES} minutes`);
});

let stopped = false;
async function collect() {
  if (stopped) return;
  try {
    const result = await refreshNews(db);
    console.log("RSS 수집 완료:", {
      checks: result.feedsChecked,
      fetched: result.fetchedItems,
      stored: result.storedItems,
      duplicates: result.duplicatesMarked,
      errors: result.errors.length
    });
  } catch (error) {
    console.error("RSS 수집 실패:", error instanceof Error ? error.message : error);
  }
}

collect();
const timer = setInterval(collect, REFRESH_INTERVAL_MS);
timer.unref();

function shutdown(signal: NodeJS.Signals) {
  if (stopped) return;
  stopped = true;
  clearInterval(timer);
  console.log(`${signal} 수신, 서버 종료`);
  server.close(() => {
    void keywordModel.close().finally(() => {
      try { db.close(); } catch { /* ignore */ }
      process.exit(0);
    });
  });
}

process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));
