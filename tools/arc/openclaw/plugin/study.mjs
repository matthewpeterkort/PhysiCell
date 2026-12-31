import { readFileSync, writeFileSync, linkSync, unlinkSync, lstatSync } from "node:fs";
import { join } from "node:path";
import { randomUUID } from "node:crypto";
import { setTimeout as delay } from "node:timers/promises";

const str = { type: "string", minLength: 1, maxLength: 1200 };
const evidence = { type: "array", items: str, minItems: 1, maxItems: 4, uniqueItems: true };
const branch = {
  type: "object", additionalProperties: false, required: ["tool", "instruction"],
  properties: {
    tool: { type: "string", enum: ["propose_test", "interpret_result", "cite_source"] },
    instruction: { ...str, maxLength: 300 },
  },
};
const fields = {
  cite_source: { path: str, reason: str },
  propose_test: {
    mechanism: str, rival: str, prediction: str, alternative: str,
    if_supported: branch, if_rejected: branch, if_unclear: branch,
    kind: { type: "string", enum: ["analysis", "calibration", "engine", "control"] },
    direction: { type: "string", enum: ["increase", "decrease"] },
    min_effect: { type: "number", exclusiveMinimum: 0 },
  },
  submit_artifact: { path: str },
  interpret_result: { evidence, conclusion: str, limitation: str },
  report_dependency: { missing: str, attempted: str, wake_file: str },
};
const descriptions = {
  cite_source: "Submit a sourced inventory JSON path and explain the extraction or correction.",
  propose_test: "Commit competing predictions and three distinct decisions before preparing a test.",
  submit_artifact: "Submit the run specification JSON path. The controller binds IDs and executes it.",
  interpret_result: "Cite compact evidence files and explain the conclusion and limitations.",
  report_dependency: "Identify a missing input, the alternate route tried and the file that would resolve it.",
};

export function submit(root, tool, args) {
  const brief = JSON.parse(readFileSync(join(root, "current-work.json"), "utf8"));
  if (!Object.hasOwn(fields, tool) || !brief.allowed?.includes(tool) ||
      !/^[a-f0-9]{24}$/.test(brief.action) || !Number.isSafeInteger(brief.revision)) {
    throw new Error("Read current-work.json and use an allowed action.");
  }
  const keys = Object.keys(fields[tool]).filter(k => fields[tool][k] !== branch || Object.hasOwn(args ?? {}, k));
  if (!args || typeof args !== "object" || Object.keys(args).length !== keys.length ||
      keys.some(k => !Object.hasOwn(args, k))) throw new Error("Required fields " + keys.join(", "));
  for (const key of keys) {
    const schema = fields[tool][key];
    const value = args[key];
    const valid = schema === branch ? value && Object.keys(value).length === 2
        && branch.properties.tool.enum.includes(value.tool)
        && typeof value.instruction === "string" && value.instruction.trim().length > 0
        && value.instruction.length <= branch.properties.instruction.maxLength
      : schema.enum ? schema.enum.includes(value)
      : schema.type === "number" ? Number.isFinite(value) && value > 0
      : schema.type === "array" ? Array.isArray(value) && value.length > 0 && value.length <= 4
        && new Set(value).size === value.length && value.every(s => typeof s === "string" && s.trim())
      : typeof value === "string" && value.trim().length > 0 && value.length <= schema.maxLength;
    if (!valid) throw new Error("Invalid " + key + ". Read the current assignment.");
  }
  const canonical = Object.fromEntries(keys.map(key => [key, args[key]]));
  const body = JSON.stringify({action: brief.action, revision: brief.revision, tool, args: canonical,
    ...(brief.investigate ? {wait: true} : {})});
  if (Buffer.byteLength(body) > 16384) throw new Error("Action exceeds 16 KiB.");
  const dst = join(root, "reply-" + brief.action + ".json");
  const temp = join(root, ".reply-" + randomUUID());
  writeFileSync(temp, body, {mode: 0o600, flag: "wx"});
  try {
    linkSync(temp, dst);
  } catch (err) {
    if (err.code !== "EEXIST" || !lstatSync(dst).isFile() || readFileSync(dst, "utf8") !== body)
      throw new Error("A different reply is already recorded for this action. Read current-work.json.");
  } finally {
    unlinkSync(temp);
  }
  return brief;
}

function result(text) {
  return {content: [{type: "text", text}]};
}

// The controller commits each validated step before replacing the brief atomically.
export async function continuation(root, brief, signal, timeout = 90000) {
  const deadline = Date.now() + timeout;
  while (brief.investigate && Date.now() < deadline && !signal?.aborted) {
    const next = JSON.parse(readFileSync(join(root, "current-work.json"), "utf8"));
    if (next.previous === brief.action) {
      if (next.done) return result(next.done + " Summarize the evidence and end this investigation. " +
        (next.measurement ? JSON.stringify(next.measurement) : ""));
      const {phase, point, instruction, issue, allowed, follow_up, measurement, manager} = next;
      return result("Continue now in this turn. Read current-work.json for details. " +
        JSON.stringify({phase, point, instruction, issue, allowed, follow_up, measurement, manager}));
    }
    if (next.action !== brief.action) break;
    await delay(300, undefined, {signal});
  }
  return result("The controller owns this submission. End this turn without resubmitting. It will resume from the saved step.");
}

export function registerStudy(api, root) {
  for (const [name, properties] of Object.entries(fields)) {
    api.registerTool({
      name, label: name, description: descriptions[name],
      parameters: {type: "object", properties, required: Object.keys(properties).filter(k => properties[k] !== branch),
        additionalProperties: false},
      async execute(_id, params, signal) {
        return continuation(root, submit(root, name, params), signal);
      },
    });
  }
}
