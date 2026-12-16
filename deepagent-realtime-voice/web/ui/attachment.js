// @ts-check
/**
 * Document attachment: checks a picked PDF / DOCX and uploads it to the
 * server, which converts it to Markdown for the agent's read_document tool
 * and announces in the conversation that it is ready.
 */

export const DOCUMENT_EXTENSIONS = [".pdf", ".docx"];
export const DOCUMENT_ACCEPT =
  ".pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document";
export const DEFAULT_DOCUMENT_MAX_MB = 3;

/**
 * Same checks (and messages) as the server, so a bad pick fails instantly.
 * @param {{ name: string, size: number }} file
 * @param {number} [maxMb]
 * @returns {string} the problem, or "" when the file can be uploaded
 */
export function validateDocumentFile(file, maxMb = DEFAULT_DOCUMENT_MAX_MB) {
  const name = (file?.name || "").toLowerCase();
  if (!DOCUMENT_EXTENSIONS.some((ext) => name.endsWith(ext))) {
    return "Only PDF and DOCX documents are supported.";
  }
  if (!file.size) return "The file is empty.";
  if (file.size > maxMb * 1024 * 1024) return `The document is larger than ${maxMb} MB.`;
  return "";
}

/**
 * @typedef {{ name: string, kind: "pdf" | "docx", chars: number, sizeBytes: number }} AttachedDocument
 */

/**
 * Upload the raw file; resolves with the converted document's summary.
 * @param {Blob & { name: string }} file
 * @param {typeof fetch} [fetchImpl]
 * @returns {Promise<AttachedDocument & { announced: boolean }>}
 */
export async function uploadDocument(file, fetchImpl = fetch) {
  const res = await fetchImpl(`api/document?name=${encodeURIComponent(file.name)}`, {
    method: "POST",
    headers: { "Content-Type": file.type || "application/octet-stream" },
    body: file,
  });
  const json = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(typeof json.detail === "string" ? json.detail : `Upload failed (${res.status}).`);
  }
  return json;
}

/**
 * The document this browser already has attached (it survives reconnects).
 * @param {typeof fetch} [fetchImpl]
 * @returns {Promise<AttachedDocument | null>}
 */
export async function fetchAttachedDocument(fetchImpl = fetch) {
  const res = await fetchImpl("api/document");
  if (!res.ok) return null;
  const json = await res.json().catch(() => ({}));
  return json.document ?? null;
}
