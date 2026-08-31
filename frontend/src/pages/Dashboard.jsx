import { useEffect, useState } from "react";
import {
  FileText,
  Layers3,
  Sparkles,
  ArrowRight,
  Upload,
} from "lucide-react";

import PaperCard from "../components/PaperCard";

const API_URL = "http://localhost:8000";

function Dashboard() {
  const [papers, setPapers] = useState([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch(`${API_URL}/papers`)
      .then((response) => {
        if (!response.ok) {
          throw new Error("Failed to fetch papers");
        }

        return response.json();
      })
      .then((data) => {
        setPapers(Array.isArray(data) ? data : []);
      })
      .catch((error) => {
        console.error("Could not load papers:", error);
      })
      .finally(() => {
        setLoading(false);
      });
  }, []);

  const totalChunks = papers.reduce(
    (total, paper) => total + (paper.num_chunks || 0),
    0
  );

  return (
    <main className="dashboard">
      <section className="welcome">
        <div>
          <p className="eyebrow">RESEARCH WORKSPACE</p>

          <h1>
            Good morning, Diya <span>👋</span>
          </h1>

          <p className="welcome-description">
            Explore, understand and connect knowledge across your
            research papers.
          </p>
        </div>

        <button className="upload-button">
          <Upload size={18} />
          Upload Paper
        </button>
      </section>

      <section className="ask-banner">
        <div className="ask-icon">
          <Sparkles size={23} />
        </div>

        <div className="ask-content">
          <span>RESEARCHLENS AI</span>

          <h2>Ask anything about your research</h2>

          <p>
            Search across your papers and find evidence-backed answers.
          </p>
        </div>

        <button className="ask-button">
          Start asking
          <ArrowRight size={17} />
        </button>
      </section>

      <section className="stats-grid">
        <div className="stat-card">
          <div className="stat-icon">
            <FileText size={20} />
          </div>

          <div>
            <span>Total Papers</span>
            <strong>{loading ? "—" : papers.length}</strong>
          </div>
        </div>

        <div className="stat-card">
          <div className="stat-icon">
            <Layers3 size={20} />
          </div>

          <div>
            <span>Knowledge Chunks</span>
            <strong>{loading ? "—" : totalChunks}</strong>
          </div>
        </div>

        <div className="stat-card">
          <div className="stat-icon">
            <Sparkles size={20} />
          </div>

          <div>
            <span>AI Ready</span>
            <strong>{papers.length > 0 ? "Yes" : "—"}</strong>
          </div>
        </div>
      </section>

      <section className="papers-section">
        <div className="section-heading">
          <div>
            <p className="eyebrow">LIBRARY</p>
            <h2>Recent papers</h2>
          </div>

          <button className="view-all">
            View all
            <ArrowRight size={16} />
          </button>
        </div>

        {loading ? (
          <div className="empty-state">
            Loading your research library...
          </div>
        ) : papers.length === 0 ? (
          <div className="empty-state">
            <FileText size={30} />

            <h3>Your research library is empty</h3>

            <p>
              Upload your first research paper to start building
              your knowledge base.
            </p>
          </div>
        ) : (
          <div className="papers-grid">
            {papers.slice(0, 6).map((paper) => (
              <PaperCard
                key={paper.paper_id}
                paper={paper}
              />
            ))}
          </div>
        )}
      </section>
    </main>
  );
}

export default Dashboard;