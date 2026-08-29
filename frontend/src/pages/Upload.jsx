// [Adiya] Upload page — STUB.
// Minimal working version so Smruti's /upload endpoint can be tested end-to-end
// from the browser; polish is Adiya's to do.
import { useState } from "react";
import { uploadPaper } from "../api/client";

export default function Upload() {
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("idle");

  async function handleFileChange(e) {
    const file = e.target.files[0];
    if (!file) return;
    setStatus("uploading");
    try {
      const data = await uploadPaper(file);
      setResult(data);
      setStatus("done");
    } catch (err) {
      setStatus("error");
      console.error(err);
    }
  }

  return (
    <div>
      <h2>Upload a paper</h2>
      <input type="file" accept="application/pdf" onChange={handleFileChange} />
      {status === "uploading" && <p>Processing...</p>}
      {status === "error" && <p>Upload failed — check the console.</p>}
      {result && (
        <pre>{JSON.stringify(result, null, 2)}</pre>
      )}
      {/* TODO(Adiya): replace the raw JSON dump with a real structured-fields
          summary view once the design is ready. */}
    </div>
  );
}
