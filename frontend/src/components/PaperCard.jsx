import { FileText, ArrowUpRight } from "lucide-react";

function PaperCard({ paper }) {
  const fields = paper.fields || paper.structured_fields || {};

  return (
    <div className="paper-card">
      <div className="paper-card-top">
        <div className="paper-icon">
          <FileText size={21} />
        </div>

        <button className="card-action">
          <ArrowUpRight size={17} />
        </button>
      </div>

      <h3>{paper.filename || "Untitled Paper"}</h3>

      <p className="paper-method">
        {fields.method || "Research paper"}
      </p>

      <div className="paper-meta">
        <span>
          Dataset: {fields.dataset || "Not extracted"}
        </span>
      </div>
    </div>
  );
}

export default PaperCard;