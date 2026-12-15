// The release build embeds only the public pair. EdgeOne does not need an
// origin, a storage credential, or any signing material.
import { handleCatalogRequest } from "./index.js";

const assets = {
  "catalog.json": __CATALOG_JSON__,
  "catalog.signature.json": __CATALOG_SIGNATURE_JSON__,
};

export function onRequest({ request }) {
  return handleCatalogRequest(request, (name) => new Response(assets[name]));
}
