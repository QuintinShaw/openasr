import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { buildEdgeOne } from "./build-edgeone.mjs";

const url = "https://catalog.openasr.org/v1/catalog.json";
const origin = "https://catalog.openasr.cn";
const name = "catalog.json";
const signature = "catalog.signature.json";

async function fixture(t, visible = true) {
  const dir = await mkdtemp(join(tmpdir(), "catalog-host-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const bytes = JSON.stringify({ catalog_url: url, models: [{ public: visible, text: "你好" }] }, null, 2) + "\n";
  const digest = createHash("sha256").update(bytes).digest("hex");
  const signed = JSON.stringify({ catalog_url: url, catalog_sha256: digest }) + "\n";
  await writeFile(join(dir, name), bytes);
  await writeFile(join(dir, signature), signed);
  const out = join(dir, "site");
  return { bytes, signed, out, dir, build: () => buildEdgeOne(join(dir, name), join(dir, signature), out) };
}

test("EdgeOne bundle exposes just the two byte-exact public responses", async (t) => {
  const { bytes, signed, out, build } = await fixture(t);
  await build();
  assert.deepEqual(await readdir(out), ["edge-functions"]);
  const functions = join(out, "edge-functions");
  assert.deepEqual(await readdir(functions), ["[[default]].js"]);
  const code = await readFile(join(functions, "[[default]].js"));
  const { onRequest } = await import("data:text/javascript;base64," + code.toString("base64"));
  const call = (path, method = "GET") => onRequest({ request: new Request(origin + path, { method }) });
  for (const [file, body] of [[name, bytes], [signature, signed]]) {
    const response = await call("/v1/" + file + "?cb=1");
    assert.equal(response.status, 200);
    assert.equal(response.headers.get("access-control-allow-origin"), "*");
    assert.equal(response.headers.get("cache-control"), "public, max-age=300");
    assert.deepEqual(Buffer.from(await response.arrayBuffer()), Buffer.from(body));
  }
  assert.equal((await call("/v1/catalog.json", "OPTIONS")).status, 204);
  assert.equal((await call("/v1/catalog.json", "POST")).status, 405);
  for (const path of ["/", "/catalog.json", "/v1/catalog.json/", "/v1/catalog.private.json"]) {
    assert.equal((await call(path)).status, 403);
  }
  await assert.rejects(build(), { code: "EEXIST" });
});

test("refuses mismatched or private catalog inputs before packaging", async (t) => {
  const staged = await fixture(t, false);
  await assert.rejects(staged.build(), /signed public catalog/);
  const mixed = await fixture(t);
  await writeFile(join(mixed.dir, name), mixed.bytes + "\n");
  await assert.rejects(mixed.build(), /signed public catalog/);
});
