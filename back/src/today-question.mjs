import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import namu from "../namu-hot.js";
import youtube from "../youtube-hot.js";
import { BACK_DIR } from "./config.mjs";

const MODEL_SCRIPT_PATH = path.join(BACK_DIR, "fasttext", "model.py");
const GROUPS_SCRIPT_PATH = path.join(BACK_DIR, "analytics", "today_question.py");
const PYTHON_CANDIDATES = [
  path.join(BACK_DIR, ".venv", "Scripts", "python.exe"),
  path.join(BACK_DIR, ".venv", "bin", "python")
];

const PYTHON_TIMEOUT_MS = Number(process.env.MODEL_TIMEOUT_MS) || 60_000;

function runPython(payload, scriptPath = MODEL_SCRIPT_PATH) {
  const python = process.env.PYTHON || PYTHON_CANDIDATES.find(fs.existsSync) || "python";
  return new Promise((resolve, reject) => {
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
    let stdout = "";
    let stderr = "";
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      child.kill();
      reject(new Error(`Python script timed out after ${PYTHON_TIMEOUT_MS}ms`));
    }, PYTHON_TIMEOUT_MS);
    timer.unref();

    child.stdout.setEncoding("utf8").on("data", chunk => { stdout += chunk; });
    child.stderr.setEncoding("utf8").on("data", chunk => { stderr += chunk; });
    child.once("error", error => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      reject(error);
    });
    child.once("close", code => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (code !== 0) return reject(new Error(stderr.trim() || `Python exited with code ${code}`));
      try { resolve(JSON.parse(stdout)); }
      catch (error) { reject(new Error(`Python returned invalid JSON: ${error.message}`)); }
    });
    child.stdin.end(JSON.stringify(payload));
  });
}

export function createTodayQuestionHandler({
  getNamuRankings = namu.fetchNamuRankings,
  getYoutubeRankings = youtube.getYoutubeRankings,
  getRepresentativeWords = words => runPython({ words }),
  getKeywordGroups = payload => runPython(payload, GROUPS_SCRIPT_PATH)
} = {}) {
  return async (req, res) => {
    try {
      const [youtubeTags, namuTags] = await Promise.all([
        getYoutubeRankings(),
        getNamuRankings()
      ]);
      const representativeWords = await getRepresentativeWords([...youtubeTags, ...namuTags]);
      const response = { youtubeTags, namuTags, representativeWords };
      if (req.query?.grouped === "1") {
        response.keywordGroups = await getKeywordGroups({ youtubeTags, namuTags });
      }
      res.json(response);
    } catch (error) {
      res.status(502).json({
        error: error instanceof Error ? error.message : "랭킹 정보를 가져오지 못했습니다."
      });
    }
  };
}
