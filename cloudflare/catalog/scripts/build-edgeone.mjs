import { createHash } from "node:crypto";
import { mkdirSync, readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { build } from "esbuild";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const production = "https://catalog.openasr.org/v1/catalog.json";

export async function buildEdgeOne(catalogPath, signaturePath, output) {
  // Signature verification belongs to the release gate. Refuse mixed pairs
  // and private projections here as well, before creating any upload files.
  const raw = readFileSync(catalogPath, "utf8");
  const sig = readFileSync(signaturePath, "utf8");
  const catalog = JSON.parse(raw);
  const signature = JSON.parse(sig);
  if (signature.catalog_url !== production || catalog.catalog_url !== production ||
      createHash("sha256").update(raw).digest("hex") !== signature.catalog_sha256 ||
      !Array.isArray(catalog.models) || !catalog.models.length ||
      catalog.models.some((model) => model.public !== true)) {
    throw new Error("Expected the matching signed public catalog pair");
  }
  // Never pick up an old bundle, auth file or other asset from a prior run.
  mkdirSync(output, { mode: 0o700 });
  await build({
    entryPoints: [join(root, "src/index.edgeone.js")],
    bundle: true,
    format: "esm",
    platform: "browser",
    target: "es2022",
    outfile: join(output, "edge-functions", "[[default]].js"),
    define: {
      __CATALOG_JSON__: JSON.stringify(raw),
      __CATALOG_SIGNATURE_JSON__: JSON.stringify(sig),
    },
  });
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  if (args.length !== 3) {
    throw new Error("Usage: build-edgeone.mjs CATALOG SIGNATURE NEW_OUTPUT_DIR");
  }
  await buildEdgeOne(...args);
}
