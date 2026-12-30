import { useEffect, useState } from "react";
import { Settings as SettingsIcon, BrainCircuit, Database } from "lucide-react";

import { getHealth } from "../services/api";

function Settings() {
  const [health, setHealth] = useState(null);

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch(() => setHealth(null));
  }, []);

  return (
    <div className="page">
      <header className="page-header">
        <div>
          <p className="eyebrow">CONFIGURATION</p>
          <h1>Settings</h1>
          <p className="page-description">
            View your AI platform configuration.
          </p>
        </div>
      </header>

      <section className="content-card settings-item">
        <BrainCircuit size={23} />
        <div>
          <h3>Language Model</h3>
          <p>Ollama · {health?.llm || "llama3.2:3b"}</p>
        </div>
      </section>

      <section className="content-card settings-item">
        <Database size={23} />
        <div>
          <h3>Vector Database</h3>
          <p>FAISS · Local storage (IndexFlatIP + IndexIDMap2)</p>
        </div>
      </section>

      <section className="content-card settings-item">
        <SettingsIcon size={23} />
        <div>
          <h3>Embedding Model</h3>
          <p>
            SentenceTransformers ·{" "}
            {health?.embedding_model || "sentence-transformers/all-MiniLM-L6-v2"}
          </p>
        </div>
      </section>
    </div>
  );
}

export default Settings;
