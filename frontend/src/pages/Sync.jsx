import { useEffect, useState } from "react";
import {
  RefreshCw,
  Clock,
  Database,
  CheckCircle2,
  AlertCircle,
  FileText,
} from "lucide-react";

import {
  getSyncStatus,
  getDocuments,
  syncDrive,
  connectGoogleDrive,
} from "../services/api";

function Sync() {
  const [syncStatus, setSyncStatus] = useState(null);
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [syncResult, setSyncResult] = useState(null);
  const [error, setError] = useState("");

  async function loadStatus() {
    try {
      setLoading(true);
      setError("");
      const [statusData, docsData] = await Promise.all([
        getSyncStatus(),
        getDocuments(),
      ]);
      setSyncStatus(statusData);
      setDocuments(docsData.documents || []);
    } catch (err) {
      setError(
        err.response?.data?.detail || "Unable to load synchronization status."
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadStatus();
  }, []);

  async function handleSync(forceFull = false) {
    try {
      setSyncing(true);
      setError("");
      setSyncResult(null);

      await syncDrive(forceFull, true);

      // Poll /sync-status until background job finishes.
      let finished = false;
      while (!finished) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        const statusData = await getSyncStatus();
        setSyncStatus(statusData);

        if (statusData.status !== "running") {
          finished = true;
          const docsData = await getDocuments();
          setDocuments(docsData.documents || []);

          if (statusData.status === "failed") {
            setError(statusData.last_error || "Synchronization failed.");
          } else {
            setSyncResult({
              mode: forceFull ? "full" : "incremental",
              files_indexed: statusData.files_indexed,
              files_updated: statusData.files_updated,
              files_deleted: statusData.files_deleted,
              files_skipped: statusData.files_skipped,
              files_failed: statusData.files_failed,
              errors: [],
            });
          }
        }
      }
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          "Synchronization failed. Please check your connection and try again."
      );
    } finally {
      setSyncing(false);
    }
  }

  function formatTimestamp(ts) {
    if (!ts) return "Never";
    return new Date(ts).toLocaleString();
  }

  return (
    <div className="page">
      <header className="page-header">
        <div>
          <p className="eyebrow">KNOWLEDGE PIPELINE</p>
          <h1>Synchronization</h1>
          <p className="page-description">
            Manage incremental Google Drive indexing into FAISS and SQLite.
          </p>
        </div>

        <button
          className="icon-button"
          onClick={loadStatus}
          disabled={loading || syncing}
          title="Refresh status"
        >
          <RefreshCw size={18} className={loading ? "spin" : ""} />
        </button>
      </header>

      {error && <div className="error-banner">{error}</div>}

      <section className="content-card">
        <div className="sync-header-row">
          <div>
            <h2>Google Drive Synchronization</h2>
            <p className="small-text">
              {syncStatus?.drive_email
                ? `Account: ${syncStatus.drive_email} · `
                : ""}
              {syncStatus?.has_checkpoint
                ? "Incremental checkpoint active — detects new, modified, and deleted files."
                : "Initial full synchronization will index all supported Drive documents."}
            </p>
          </div>

          <div className="sync-actions">
            {!syncStatus?.drive_connected && !loading ? (
              <button className="primary-button" onClick={connectGoogleDrive}>
                Connect Google Drive
              </button>
            ) : (
              <>
                <button
                  className="primary-button sync-btn"
                  onClick={() => handleSync(false)}
                  disabled={syncing || loading}
                >
                  <RefreshCw
                    size={16}
                    className={syncing ? "spin" : ""}
                  />
                  {syncing ? "Synchronizing..." : "Sync Drive"}
                </button>
                <button
                  className="secondary-button"
                  onClick={() => handleSync(true)}
                  disabled={syncing || loading}
                >
                  Full Re-Sync
                </button>
              </>
            )}
          </div>
        </div>

        {syncing && (
          <div className="sync-progress-banner">
            <RefreshCw size={18} className="spin" />
            <span>
              Downloading, extracting, chunking, and embedding documents...
            </span>
          </div>
        )}

        {syncResult && (
          <div className="sync-success-banner">
            <CheckCircle2 size={18} />
            <span>
              {syncResult.mode === "full" ? "Full" : "Incremental"} sync
              completed: {syncResult.files_indexed} indexed,{" "}
              {syncResult.files_updated} updated, {syncResult.files_deleted}{" "}
              deleted, {syncResult.files_skipped} skipped
              {syncResult.files_failed > 0
                ? `, ${syncResult.files_failed} failed`
                : ""}
              .
            </span>
          </div>
        )}

        {syncResult?.errors?.length > 0 && (
          <div className="error-banner" style={{ marginTop: "14px" }}>
            <strong>Some documents could not be processed:</strong>
            <ul className="sync-error-list">
              {syncResult.errors.map((item) => (
                <li key={item.doc_id}>
                  {item.file_name}: {item.error}
                </li>
              ))}
            </ul>
          </div>
        )}

        <div className="sync-metrics-grid">
          <div className="sync-metric">
            <span>Status</span>
            <strong>{syncStatus?.status || "idle"}</strong>
          </div>
          <div className="sync-metric">
            <span>Last Synced</span>
            <strong>{formatTimestamp(syncStatus?.last_sync_at)}</strong>
          </div>
          <div className="sync-metric">
            <span>Indexed Documents</span>
            <strong>{syncStatus?.total_documents ?? 0}</strong>
          </div>
          <div className="sync-metric">
            <span>FAISS Vectors</span>
            <strong>{syncStatus?.total_vectors ?? 0}</strong>
          </div>
        </div>
      </section>

      <section className="document-section">
        <div className="document-heading">
          <div>
            <h2>Indexed Documents ({documents.length})</h2>
            <p>Documents stored in SQLite and indexed in FAISS</p>
          </div>
        </div>

        {loading && (
          <div className="document-message">
            <RefreshCw className="spin" size={22} />
            <p>Loading indexed documents...</p>
          </div>
        )}

        {!loading && documents.length === 0 && (
          <div className="document-message">
            <Database size={28} />
            <p>
              No documents indexed yet. Click &ldquo;Sync Drive&rdquo; to build
              your knowledge base.
            </p>
          </div>
        )}

        {!loading && documents.length > 0 && (
          <div className="document-table-wrapper">
            <table className="document-table">
              <thead>
                <tr>
                  <th>DOCUMENT</th>
                  <th>STATUS</th>
                  <th>CHUNKS</th>
                  <th>LAST SYNCED</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((doc) => (
                  <tr key={doc.doc_id}>
                    <td>
                      <div className="document-name">
                        <FileText size={18} />
                        <span>{doc.file_name}</span>
                      </div>
                    </td>
                    <td>
                      <span
                        className={`status-badge ${
                          doc.sync_status === "synced"
                            ? "badge-synced"
                            : "badge-failed"
                        }`}
                      >
                        {doc.sync_status}
                      </span>
                    </td>
                    <td>{doc.chunk_count ?? 0}</td>
                    <td className="date-cell">
                      {formatTimestamp(doc.last_synced_at)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="content-card sync-info">
        {syncStatus?.last_error ? (
          <>
            <AlertCircle size={20} color="#ff929e" />
            <div>
              <strong>Last sync error</strong>
              <p>{syncStatus.last_error}</p>
            </div>
          </>
        ) : (
          <>
            <Clock size={20} />
            <div>
              <strong>Real-time change detection</strong>
              <p>
                Checks for Google Drive changes every 10 seconds and
                re-indexes only when files are added, modified, or deleted.
              </p>
            </div>
          </>
        )}
      </section>
    </div>
  );
}

export default Sync;
