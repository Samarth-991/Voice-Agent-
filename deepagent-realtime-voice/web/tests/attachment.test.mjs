import assert from "node:assert/strict";
import test from "node:test";
import {
  fetchAttachedDocument,
  uploadDocument,
  validateDocumentFile,
} from "../ui/attachment.js";

const MB = 1024 * 1024;

test("only PDF and DOCX files up to the size limit pass", () => {
  assert.equal(validateDocumentFile({ name: "Report.PDF", size: 2 * MB }), "");
  assert.equal(validateDocumentFile({ name: "notes.docx", size: 3 * MB }), "");
  for (const name of ["notes.doc", "slides.pptx", "image.png", "pdf", ""]) {
    assert.equal(validateDocumentFile({ name, size: 10 }), "Only PDF and DOCX documents are supported.");
  }
  assert.equal(validateDocumentFile({ name: "big.pdf", size: 3 * MB + 1 }), "The document is larger than 3 MB.");
  assert.equal(validateDocumentFile({ name: "big.pdf", size: 2 * MB + 1 }, 2), "The document is larger than 2 MB.");
  assert.equal(validateDocumentFile({ name: "empty.pdf", size: 0 }), "The file is empty.");
});

test("upload posts the raw file and returns the server's summary", async () => {
  /** @type {{ url: string, init: RequestInit }[]} */
  const calls = [];
  const fakeFetch = async (url, init) => {
    calls.push({ url, init });
    return new Response(JSON.stringify({ name: "Q3 report.pdf", kind: "pdf", chars: 1200, sizeBytes: 9, announced: true }));
  };
  const file = new File(["%PDF-1.4"], "Q3 report.pdf", { type: "application/pdf" });
  const doc = await uploadDocument(file, fakeFetch);
  assert.equal(doc.announced, true);
  assert.equal(calls[0].url, "api/document?name=Q3%20report.pdf");
  assert.equal(calls[0].init.method, "POST");
  assert.equal(calls[0].init.body, file);
  assert.deepEqual(calls[0].init.headers, { "Content-Type": "application/pdf" });
});

test("upload errors carry the server's message", async () => {
  const file = new File(["x"], "fake.pdf");
  const rejecting = async () => new Response(JSON.stringify({ detail: "This file is not a valid PDF." }), { status: 415 });
  await assert.rejects(uploadDocument(file, rejecting), { message: "This file is not a valid PDF." });
  const broken = async () => new Response("<html>bad gateway</html>", { status: 502 });
  await assert.rejects(uploadDocument(file, broken), { message: "Upload failed (502)." });
});

test("the attached document is looked up on connect", async () => {
  const summary = { name: "kept.docx", kind: "docx", chars: 10, sizeBytes: 900 };
  assert.deepEqual(await fetchAttachedDocument(async () => new Response(JSON.stringify({ document: summary }))), summary);
  assert.equal(await fetchAttachedDocument(async () => new Response(JSON.stringify({ document: null }))), null);
  assert.equal(await fetchAttachedDocument(async () => new Response("", { status: 500 })), null);
});
