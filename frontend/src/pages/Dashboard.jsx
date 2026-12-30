import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Database,
  FileText,
  Cloud,
  Activity,
  ArrowUpRight,
  RefreshCw,
  MessageSquare,
} from "lucide-react";

import { getHealth, getSyncStatus } from "../services/api";

function Dashboard() {
  const [health, setHealth] = useState(null);
  const [syncStatus, setSyncStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadDashboard() {
    try {
      setLoading(true);
      setError("");

      const [healthData, statusData] = await Promise.all([
        getHealth(),
        getSyncStatus().catch(() => null),
      ]);

      setHealth(healthData);
      setSyncStatus(statusData);
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          "Cannot connect to the Highwatch AI backend."
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadDashboard();
  }, []);

  const stats = [
    {
      title: "Indexed Documents",
      value: syncStatus ? syncStatus.total_documents : "--",
      description: syncStatus
        ? `${syncStatus.total_chunks} chunks in SQLite`
        : "Synchronized documents",
      icon: FileText,
    },
    {
      title: "Vector Database",
      value: syncStatus ? `${syncStatus.total_vectors} vectors` : "FAISS",
      description: "Semantic search index",
      icon: Database,
    },
    {
      title: "LLM Engine",
      value: health?.llm || "Checking...",
      description: "Configured language model",
      icon: Activity,
    },
    {
      title: "Google Drive",
      value: syncStatus
        ? syncStatus.drive_connected
          ? "Connected"
          : "Disconnected"
        : "--",
      description: syncStatus?.drive_email
        ? syncStatus.drive_email
        : syncStatus?.last_sync_at
          ? `Last sync: ${new Date(syncStatus.last_sync_at).toLocaleDateString()}`
          : "Document integration",
      icon: Cloud,
    },
  ];

  return (
    <div className="page">
      <header className="page-header">
        <div>
          <p className="eyebrow">OVERVIEW</p>
          <h1>Dashboard</h1>
          <p className="page-description">
            Monitor your AI knowledge platform and connected data sources.
          </p>
        </div>

        <button
          className="icon-button"
          onClick={loadDashboard}
          disabled={loading}
          title="Refresh dashboard"
        >
          <RefreshCw size={18} className={loading ? "spin" : ""} />
        </button>
      </header>

      {error && <div className="error-banner">{error}</div>}

      <section className="welcome-panel">
        <div>
          <div className="welcome-tag">
            <span className="status-dot"></span>
            YOUR KNOWLEDGE WORKSPACE
          </div>

          <h2>Welcome to Highwatch AI</h2>

          <p>
            Connect your knowledge sources, synchronize documents, and get
            grounded answers with AI.
          </p>
        </div>

        <div className="welcome-icon">
          <Activity size={55} />
        </div>
      </section>

      <section className="section-heading">
        <div>
          <h2>Platform Overview</h2>
          <p>Current application configuration and index state</p>
        </div>
      </section>

      <section className="stats-grid">
        {stats.map((stat) => {
          const Icon = stat.icon;

          return (
            <article className="stat-card" key={stat.title}>
              <div className="stat-top">
                <div className="stat-icon">
                  <Icon size={21} />
                </div>
                <ArrowUpRight size={17} className="muted-icon" />
              </div>

              <p className="stat-title">{stat.title}</p>

              <h3 className="stat-value">{loading ? "..." : stat.value}</h3>

              <p className="stat-description">{stat.description}</p>
            </article>
          );
        })}
      </section>

      <section className="bottom-grid">
        <article className="content-card">
          <div className="card-heading">
            <div>
              <h3>Backend Status</h3>
              <p>FastAPI application connectivity</p>
            </div>
            <Activity size={20} />
          </div>

          <div className="backend-status">
            <span
              className={health ? "status-dot" : "status-dot offline"}
            ></span>

            <strong>
              {loading
                ? "Checking connection..."
                : health
                  ? "Backend connected"
                  : "Backend unavailable"}
            </strong>
          </div>

          <p className="small-text">
            {health
              ? `Environment: ${health.environment || health.Environment || "development"}`
              : "Start the FastAPI server to connect."}
          </p>

          {health && (
            <div className="model-details">
              <div>
                <span>LLM</span>
                <strong>{health.llm}</strong>
              </div>
              <div>
                <span>Embedding</span>
                <strong>{health.embedding_model}</strong>
              </div>
              {syncStatus && (
                <div>
                  <span>Sync Status</span>
                  <strong>{syncStatus.status}</strong>
                </div>
              )}
            </div>
          )}
        </article>

        <article className="content-card">
          <div className="card-heading">
            <div>
              <h3>Get Started</h3>
              <p>Continue setting up your workspace</p>
            </div>
            <MessageSquare size={20} />
          </div>

          <Link to="/sources" className="quick-action quick-action-link">
            <div className="quick-action-icon">
              <Cloud size={20} />
            </div>

            <div>
              <strong>Connect Google Drive</strong>
              <p>Browse and verify your Drive documents</p>
            </div>
          </Link>

          <Link to="/sync" className="quick-action quick-action-link">
            <div className="quick-action-icon">
              <RefreshCw size={20} />
            </div>

            <div>
              <strong>Synchronize knowledge</strong>
              <p>Process and index documents into FAISS & SQLite</p>
            </div>
          </Link>

          <Link to="/assistant" className="quick-action quick-action-link">
            <div className="quick-action-icon">
              <MessageSquare size={20} />
            </div>

            <div>
              <strong>Ask your AI assistant</strong>
              <p>Get grounded answers with source citations</p>
            </div>
          </Link>
        </article>
      </section>
    </div>
  );
}

export default Dashboard;
