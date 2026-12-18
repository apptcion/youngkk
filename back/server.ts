import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { createInterface } from "node:readline";
import { openDb } from "./src/db.mjs";
import { createApp } from "./src/api.mjs";
import { refreshNews } from "./src/collector.mjs";
import { BACK_DIR, PORT, REFRESH_INTERVAL_MS, REFRESH_INTERVAL_MINUTES } from "./src/config.mjs";

type ModelReply = { id: number; result?: string[]; error?: string };
type PendingRequest = {
  resolve: (value: string[]) => void;
  reject: (reason: Error) => void;
  timer: NodeJS.Timeout;
};

const MODEL_TIMEOUT_MS = Number(process.env.MODEL_TIMEOUT_MS) || 60_000;

class KeywordModelWorker {
  child!: ReturnType<typeof spawn>;
  nextId = 1;
  pending = new Map<number, PendingRequest>();
  stderr = "";
  closed = false;
  ready = false;

  constructor() {
    this.startWorker();
  }

  private startWorker() {
    const python = process.env.PYTHON || [
      path.join(BACK_DIR, ".venv", "Scripts", "python.exe"),
      path.join(BACK_DIR, ".venv", "bin", "python")
    ].find(fs.existsSync) || "python";
    const scriptPath = path.join(BACK_DIR, "fasttext", "model.py");
    this.stderr = "";
    this.ready = false;
    const child = spawn(python, [scriptPath], {
      cwd: BACK_DIR,
      windowsHide: true,
      env: {
        ...process.env,
        PYTHONUNBUFFERED: "1",
        PYTHONUTF8: "1",
        HF_HUB_DISABLE_SYMLINKS_WARNING: "1"
      }
    });
    this.child = child;

    const lines = createInterface({ input: child.stdout });
    lines.on("line", (line) => {
      if (this.child !== child || !line.trim()) return;
      let message: ModelReply;
      try {
        message = JSON.parse(line) as ModelReply;
      } catch {
        this.handleFailure(child, new Error(`Python model returned invalid JSON: ${line.slice(0, 200)}`));
        return;
      }
      const pending = this.pending.get(message.id);
      if (!pending) return;
      clearTimeout(pending.timer);
      this.pending.delete(message.id);
      if (message.error) pending.reject(new Error(message.error));
      else if (message.result) pending.resolve(message.result);
      else pending.reject(new Error("Python model returned an empty result"));
    });

    child.stderr.setEncoding("utf8").on("data", (chunk) => {
      if (this.child !== child) return;
      this.stderr = `${this.stderr}${chunk}`.slice(-4000);
    });
    child.once("error", (error) => this.handleFailure(child, error));
    child.once("exit", (code, signal) => {
      const details = this.stderr.trim();
      this.handleFailure(child, new Error(details || `Python model worker exited (${code ?? signal})`));
    });

    void this.warmup();
  }

  private sendRequest(payload: Record<string, unknown>, timeoutMs: number): Promise<string[]> {
    if (this.closed) {
      return Promise.reject(new Error("Python model worker is closed"));
    }
    if (this.child.exitCode !== null || this.child.signalCode !== null || this.child.stdin.destroyed) {
      this.startWorker();
    }
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => {
        if (!this.pending.delete(id)) return;
        reject(new Error(`Python model request timed out after ${timeoutMs}ms`));
      }, timeoutMs);
      timer.unref();

      this.pending.set(id, { resolve, reject, timer });
      try {
        this.child.stdin.write(`${JSON.stringify({ id, ...payload })}\n`, (error) => {
          if (error) {
            clearTimeout(timer);
            this.pending.delete(id);
            reject(error);
          }
        });
      } catch (error) {
        clearTimeout(timer);
        this.pending.delete(id);
        reject(error instanceof Error ? error : new Error(String(error)));
      }
    });
  }

  warmup(): Promise<void> {
    const startedAt = Date.now();
    return this.sendRequest({ warmup: true }, Math.max(MODEL_TIMEOUT_MS, 180_000))
      .then(() => {
        this.ready = true;
        console.log(`Keyword model ready (${Date.now() - startedAt}ms)`);
      })
      .catch((error) => {
        if (!this.closed) {
          console.error("Keyword model warmup failed:", error instanceof Error ? error.message : error);
        }
      });
  }

  representativeWords(words: string[]): Promise<string[]> {
    return this.sendRequest({ words }, MODEL_TIMEOUT_MS);
  }

  private handleFailure(child: ReturnType<typeof spawn>, error: Error) {
    if (this.child !== child) return;
    this.ready = false;
    for (const pending of this.pending.values()) {
      clearTimeout(pending.timer);
      pending.reject(error);
    }
    this.pending.clear();
  }

  async close() {
    this.closed = true;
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
