import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import test from "node:test";
import { getGlobalDispatcher, MockAgent, setGlobalDispatcher } from "undici";
import { GET } from "../src/app/collection/[...path]/route.ts";
import results from "../src/data/results.json" with { type: "json" };

const production = {
  VERCEL_ENV: "production",
  BLOB_READ_WRITE_TOKEN: "vercel_blob_rw_test_example",
};

function origin(file) {
  return `/carp-300/${file}?cache=0`;
}

function mockStore(t) {
  const original = getGlobalDispatcher();
  const env = process.env;
  const agent = new MockAgent();
  agent.disableNetConnect();
  setGlobalDispatcher(agent);
  process.env = { ...production };
  t.after(async () => {
    process.env = env;
    setGlobalDispatcher(original);
    await agent.close();
  });
  return agent.get("https://test.private.blob.vercel-storage.com");
}

function approve(t, store, entries, firstReply) {
  const hash = (value) => createHash("sha256").update(value).digest("hex");
  const manifest = Object.entries(entries).map(([file, data]) => hash(data) + "  " + file + "\n").join("");
  const previous = results.collectionSha256;
  results.collectionSha256 = hash(manifest);
  t.after(() => { results.collectionSha256 = previous; });
  const path = origin("SHA256SUMS");
  if (firstReply) store.intercept({ path }).reply(...firstReply);
  store.intercept({ path }).reply(200, manifest);
}

function request(file, site = "same-origin") {
  const path = typeof file === "string" ? file.split("/") : file;
  const request = new Request(`https://example.org/collection/${path.join("/")}`, {
    headers: { "sec-fetch-site": site },
  });
  return GET(request, { params: Promise.resolve({ path }) });
}

test("private reads require production and credentials", async (t) => {
  mockStore(t);
  for (const changes of [
    { VERCEL_ENV: undefined },
    { VERCEL_ENV: "preview" },
    { BLOB_READ_WRITE_TOKEN: undefined },
    { BLOB_READ_WRITE_TOKEN: " ", BLOB_STORE_ID: "store_test" },
    { BLOB_READ_WRITE_TOKEN: undefined, VERCEL_OIDC_TOKEN: "example" },
  ]) {
    process.env = { ...production, ...changes };
    const response = await request("index.json");
    assert.equal(response.status, 404);
    assert.equal(response.headers.get("cache-control"), "private, no-store");
  }
});

test("a configured store can use its OIDC token for the collection", async (t) => {
  const store = mockStore(t);
  approve(t, store, { "index.json": '{"documents":[]}' });
  delete process.env.BLOB_READ_WRITE_TOKEN;
  process.env.BLOB_STORE_ID = "store_test";
  process.env.VERCEL_OIDC_TOKEN = "example";
  store.intercept({ path: origin("index.json") }).reply(200, '{"documents":[]}');
  const response = await request("index.json");
  assert.equal(response.status, 200);
  assert.deepEqual(await response.json(), { documents: [] });
});

test("the collection accepts only exact asset paths and same-origin or direct requests", async (t) => {
  mockStore(t);
  for (const file of [
    "SHA256SUMS", "v1/index.json", "state.json", "attribution.csv", "index", "index.json/extra", "LICENSE.json", "pdf/..",
    "pdf/../index.json", "pdf/other/a.pdf", "pdf/a.PDF", "pdf/a.pdf.json", "pdf/a%2Fb.pdf",
    "thumb/.webp", "words/a/0.json", "words/a/6.json", "page/a/01.webp", "page/a/1.json",
    "readings/../3.json", "details/a.json/extra", ["words/a", "1.json"], ["pdf", "a/b.pdf"],
  ]) {
    assert.equal((await request(file)).status, 404, String(file));
  }
  for (const site of ["same-site", "cross-site"]) {
    assert.equal((await request("index.json", site)).status, 404);
  }
});

test("the viewer streams approved files directly from the origin with fixed headers", async (t) => {
  const store = mockStore(t);
  const files = [
    ["index.json", "application/json"],
    ["LICENSE", "text/plain; charset=utf-8"],
    ["details/a_B-3.json", "application/json"],
    ["readings/a/3.json", "application/json"],
    ["words/a/5.json", "application/json"],
    ["thumb/a.webp", "image/webp"],
    ["page/a/1.webp", "image/webp"],
    ["pdf/a.pdf", "application/pdf"],
  ];
  approve(t, store, Object.fromEntries(files.map(([file]) => [file, "fixture"])));
  for (const [file, type] of files) {
    store.intercept({ method: "GET", path: origin(file) }).reply(200, "fixture");
    const response = await request(file, type === "application/pdf" ? "none" : "same-origin");
    assert.equal(response.status, 200, file);
    assert.equal(await response.text(), "fixture");
    assert.equal(response.headers.get("content-type"), type);
    assert.equal(response.headers.get("cache-control"), "private, no-store");
    assert.equal(response.headers.get("cross-origin-resource-policy"), "same-origin");
    assert.equal(response.headers.get("x-content-type-options"), "nosniff");
    assert.equal(response.headers.has("authorization"), false);
    const disposition = file === "pdf/a.pdf" ? 'inline; filename="a.pdf"' : null;
    assert.equal(response.headers.get("content-disposition"), disposition);
  }
});

test("the collection hides missing files and private store errors", async (t) => {
  const store = mockStore(t);
  approve(t, store, { "details/missing.json": "missing", "index.json": "denied" });
  store.intercept({ path: origin("details/missing.json") }).reply(404);
  assert.equal((await request("details/missing.json")).status, 404);
  store.intercept({ path: origin("index.json") }).reply(403, "internal detail");
  const denied = await request("index.json");
  assert.equal(denied.status, 503);
  assert.equal(await denied.text(), "");
});

test("a missing or replaced checksum file prevents reads until the approved file returns", async (t) => {
  const store = mockStore(t);
  store.intercept({ path: origin("SHA256SUMS") }).reply(404);
  approve(t, store, { "index.json": "reviewed" }, [200, "replaced"]);
  store.intercept({ path: origin("index.json") }).reply(200, "reviewed");
  for (const status of [404, 404, 200]) {
    const response = await request("index.json");
    assert.equal(response.status, status);
    assert.equal(await response.text(), status === 200 ? "reviewed" : "");
  }
});

test("unlisted files and changed bytes are withheld even after the index loads", async (t) => {
  const store = mockStore(t);
  approve(t, store, { "index.json": "index", "pdf/a.pdf": "expected" });
  store.intercept({ path: origin("index.json") }).reply(200, "index");
  store.intercept({ path: origin("pdf/a.pdf") }).reply(200, "modified");
  assert.equal((await request("index.json")).status, 200);
  for (const file of ["pdf/b.pdf", "pdf/a.pdf"]) {
    const response = await request(file);
    assert.equal(response.status, 404);
    assert.equal(await response.text(), "");
  }
  getGlobalDispatcher().assertNoPendingInterceptors();
});
