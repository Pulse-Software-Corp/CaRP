import { createHash } from "node:crypto";
import { get } from "@vercel/blob";
import results from "../../../data/results.json" with { type: "json" };

function sha256(bytes: ArrayBuffer) {
  return createHash("sha256").update(new Uint8Array(bytes)).digest("hex");
}

function collectionPath(digest: string, file: string) {
  return `carp-300/${digest}/${file}`;
}

async function readManifest(digest: string) {
  const blob = await get(collectionPath(digest, "SHA256SUMS"), {
    access: "private",
    useCache: false,
    abortSignal: AbortSignal.timeout(15000),
  });
  if (!blob?.stream) return null;
  const bytes = await new Response(blob.stream).arrayBuffer();
  if (sha256(bytes) !== digest) return null;

  const files = new Map<string, string>();
  for (const line of new TextDecoder().decode(bytes).trimEnd().split("\n")) {
    const row = /^([a-f0-9]{64})  (.+)$/.exec(line);
    if (!row || files.has(row[2])) return null;
    files.set(row[2], row[1]);
  }
  return files;
}

let approved: { digest: string; files: Promise<Map<string, string> | null> } | undefined;

async function checksums(digest: string) {
  if (!approved || approved.digest !== digest) approved = { digest, files: readManifest(digest) };
  const pending = approved;
  try {
    const files = await pending.files;
    if (!files && approved === pending) approved = undefined;
    return files;
  } catch (error) {
    if (approved === pending) approved = undefined;
    throw error;
  }
}

function contentType(parts: string[]) {
  const [kind, id, page] = parts;
  if (parts.length === 1) {
    if (kind === "index.json") return "application/json";
    if (kind === "LICENSE") return "text/plain; charset=utf-8";
  }
  if (parts.length === 2) {
    if (kind === "details" && /^[A-Za-z0-9_-]+\.json$/.test(id)) return "application/json";
    if (kind === "pdf" && /^[A-Za-z0-9_-]+\.pdf$/.test(id)) return "application/pdf";
    if (kind === "thumb" && /^[A-Za-z0-9_-]+\.webp$/.test(id)) return "image/webp";
  }
  if (parts.length === 3 && /^[A-Za-z0-9_-]+$/.test(id)) {
    if (kind === "page" && /^[1-5]\.webp$/.test(page)) return "image/webp";
    if ((kind === "readings" || kind === "words") && /^[1-5]\.json$/.test(page)) return "application/json";
  }
}

function unavailable(status = 404) {
  return new Response(null, { status, headers: { "Cache-Control": "private, no-store" } });
}

export async function GET(request: Request, { params }: { params: Promise<{ path: string[] }> }) {
  const site = request.headers.get("sec-fetch-site");
  if (site && site !== "same-origin" && site !== "none") return unavailable();
  if (process.env.VERCEL_ENV !== "production") return unavailable();
  const oidc = process.env.BLOB_STORE_ID?.trim() && process.env.VERCEL_OIDC_TOKEN?.trim();
  if (!process.env.BLOB_READ_WRITE_TOKEN?.trim() && !oidc) {
    return unavailable();
  }

  const { path } = await params;
  const type = contentType(path);
  if (!type) return unavailable();
  try {
    const file = path.join("/");
    const digest = results.collectionSha256;
    const expected = (await checksums(digest))?.get(file);
    if (!expected) return unavailable();
    const blob = await get(collectionPath(digest, file), {
      access: "private",
      useCache: false,
      abortSignal: request.signal,
    });
    if (!blob?.stream) return unavailable();
    const bytes = await new Response(blob.stream).arrayBuffer();
    if (sha256(bytes) !== expected) return unavailable();
    return new Response(new Blob([bytes]).stream(), {
      headers: {
        "Content-Type": type,
        "Cache-Control": "private, no-store",
        "X-Content-Type-Options": "nosniff",
        "Cross-Origin-Resource-Policy": "same-origin",
        ...(type === "application/pdf" ? { "Content-Disposition": `inline; filename="${path[1]}"` } : {}),
      },
    });
  } catch {
    return unavailable(503);
  }
}
