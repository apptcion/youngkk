import { once } from "node:events";
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";

async function runPython(values, callback) {
  const script = fileURLToPath(new URL("./worker.py", import.meta.url));
  const child = spawn(process.env.PYTHON || "python", [script], {
    stdio: ["pipe", "pipe", "inherit"]
  });
  const exited = once(child, "close");
  const inputFailed = once(child.stdin, "error").then(([error]) => { throw error; });
  const lines = createInterface({ input: child.stdout });

  try {
    const exchange = async () => {
      child.stdin.write(`${JSON.stringify({ values })}\n`);
      for await (const line of lines) {
        const message = JSON.parse(line);
        if (message.type === "result") {
          return message.value;
        }
        if (message.type !== "callback") {
          throw new Error(`Unexpected Python message: ${message.type}`);
        }

        let reply;
        try {
          reply = { value: await callback(message.value) };
        } catch (error) {
          reply = { error: error instanceof Error ? error.message : String(error) };
        }
        child.stdin.write(`${JSON.stringify(reply)}\n`);
      }
      throw new Error("Python closed stdout before sending a result");
    };

    const [result, [code, signal]] = await Promise.race([
      Promise.all([exchange(), exited]),
      inputFailed
    ]);
    if (code !== 0) {
      throw new Error(`Python exited with ${signal || code}`);
    }
    return result;
  } finally {
    lines.close();
    child.stdin.end();
    if (child.exitCode === null && child.signalCode === null) child.kill();
  }
}

async function double(value) {
  console.log(`Node callback received ${value}`);
  return value * 2;
}

console.log(`Final result from Python: ${await runPython([2, 3, 5], double)}`);
