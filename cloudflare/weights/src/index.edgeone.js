// The build supplies the exact public /resolve paths and verified revisions.
export function onRequest({ request }) {
  const headers = { "Cache-Control": "no-store" };
  if (!["GET", "HEAD"].includes(request.method)) {
    return new Response(null, { status: 405, headers: { ...headers, Allow: "GET, HEAD" } });
  }
  const url = new URL(request.url);
  const location = !url.search && routes.get(url.pathname);
  if (!location) return new Response(null, { status: 404, headers });
  return new Response(null, { status: 302, headers: { ...headers, Location: location } });
}
