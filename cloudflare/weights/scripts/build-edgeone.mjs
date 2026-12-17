// A closed table of public, content-matched ModelScope revisions. No proxy,
// cookies, request queries, or client credentials are needed on the edge.
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";

const [catalogPath, revisionPath, output] = process.argv.slice(2);
const catalog = JSON.parse(await readFile(catalogPath, "utf8"));
const revisions = JSON.parse(await readFile(revisionPath, "utf8"));
const routes = new Map();
for (const model of catalog.models) {
  if (model.public !== true || !/^OpenASR\/[\w-][\w.-]*$/.test(model.hf_repo)) {
    throw new Error("Expected a public OpenASR repository");
  }
  for (const q of model.quants) {
    const path = "/" + model.hf_repo + "/resolve/" + model.hf_revision + "/" + q.filename;
    const revision = revisions[q.sha256];
    if (!/^[a-f0-9]{40}$/.test(model.hf_revision) || !/^[a-f0-9]{40}$/.test(revision) ||
        !/^[a-f0-9]{64}$/.test(q.sha256) || !/^[\w-][\w.-]*\.oasr$/.test(q.filename) ||
        q.url !== "https://huggingface.co" + path || routes.has(path)) {
      throw new Error("Missing or ambiguous mirror for " + q.filename);
    }
    routes.set(path, "https://www.modelscope.cn/models/" + model.hf_repo + "/resolve/" + revision + "/" + q.filename);
  }
}
if (!routes.size) throw new Error("Empty weights routing table");
const handler = await readFile(new URL("../src/index.edgeone.js", import.meta.url), "utf8");
await mkdir(output, { mode: 0o700 });
await mkdir(join(output, "edge-functions"));
await writeFile(join(output, "edge-functions", "[[default]].js"),
  "const routes = new Map(" + JSON.stringify([...routes]) + ");\n" + handler);
console.log("Pinned public weights:", routes.size);
