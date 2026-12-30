import { useEffect, useMemo, useState } from "react";

import {
  Cloud,
  FileText,
  File,
  Search,
  RefreshCw,
  ExternalLink,
  AlertCircle,
} from "lucide-react";

import {
  getAuthStatus,
  getDocuments,
  getDriveFiles,
  getSyncStatus,
  connectGoogleDrive,
} from "../services/api";

function KnowledgeSources() {
  const [files, setFiles] = useState([]);
  const [indexedMap, setIndexedMap] = useState({});
  const [connected, setConnected] = useState(false);
  const [accountEmail, setAccountEmail] = useState("");
  const [syncRunning, setSyncRunning] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("all");

  async function refreshIndexedState() {
    const [docsData, statusData] = await Promise.all([
      getDocuments().catch(() => ({ documents: [] })),
      getSyncStatus().catch(() => null),
    ]);
    const map = {};
    for (const doc of docsData.documents || []) {
      map[doc.doc_id] = doc;
    }
    setIndexedMap(map);
    setSyncRunning(statusData?.status === "running");
  }

  async function loadFiles() {
    try {
      setLoading(true);
      setError("");

      const [authData, docsData, statusData] = await Promise.all([
        getAuthStatus().catch(() => ({ connected: false })),
        getDocuments().catch(() => ({ documents: [] })),
        getSyncStatus().catch(() => null),
      ]);

      setConnected(Boolean(authData.connected));
      setAccountEmail(authData.email || "");
      setSyncRunning(statusData?.status === "running");

      const map = {};
      for (const doc of docsData.documents || []) {
        map[doc.doc_id] = doc;
      }
      setIndexedMap(map);

      if (authData.connected) {
        const response = await getDriveFiles();
        setFiles(response.files || []);
      } else {
        setFiles([]);
      }
    } catch (err) {
      setError(
        err.response?.data?.detail ||
          "Unable to retrieve Google Drive documents."
      );
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadFiles();
  }, []);

  useEffect(() => {
    if (!syncRunning) return;
    const timer = setInterval(() => {
      refreshIndexedState();
    }, 2500);
    return () => clearInterval(timer);
  }, [syncRunning]);

  const filteredFiles = useMemo(() => {
    return files.filter((file) => {
      const matchesSearch = file.name
        .toLowerCase()
        .includes(search.toLowerCase());

      const matchesType =
        filter === "all" ||
        (filter === "pdf" && file.mimeType === "application/pdf") ||
        (filter === "doc" &&
          file.mimeType === "application/vnd.google-apps.document") ||
        (filter === "txt" && file.mimeType === "text/plain");

      return matchesSearch && matchesType;
    });
  }, [files, search, filter]);

  function getFileType(mimeType) {
    if (mimeType === "application/pdf") return "PDF";

    if (mimeType === "application/vnd.google-apps.document") {
      return "Google Docs";
    }

    if (mimeType === "text/plain") return "TXT";

    return "Unknown";
  }

  function formatDate(date) {
    if (!date) return "--";
    return new Date(date).toLocaleDateString("en-IN", {
      day: "2-digit",
      month: "short",
      year: "numeric",
    });
  }

  return (
    <div className="page">
      <header className="page-header">
        <div>
          <p className="eyebrow">DATA MANAGEMENT</p>
          <h1>Knowledge Sources</h1>
          <p className="page-description">
            Browse and manage documents connected to Highwatch AI.
          </p>
        </div>

        <button
          className="icon-button"
          onClick={loadFiles}
          disabled={loading}
          title="Refresh documents"
        >
          <RefreshCw size={18} className={loading ? "spin" : ""} />
        </button>
      </header>

      <section className="content-card drive-summary">
        <div className="source-icon">
          <Cloud size={27} />
        </div>

        <div className="source-info">
          <h2>Google Drive</h2>
          <p>
            {connected
              ? "Connected document source (PDF, Google Docs, TXT)"
              : "Connect your Google Drive account to index documents"}
          </p>
          <span
            className={`connection-label ${connected ? "" : "disconnected"}`}
          >
            <span
              className={`status-dot ${connected ? "" : "offline"}`}
            ></span>
            {connected
              ? accountEmail
                ? `Connected as ${accountEmail}`
                : "Connected"
              : "Not connected"}
          </span>
        </div>

        <button className="primary-button" onClick={connectGoogleDrive}>
          {connected ? "Reconnect Drive" : "Connect Google Drive"}
        </button>
      </section>

      <section className="document-section">
        {syncRunning && (
          <div className="sync-progress-banner" style={{ marginBottom: "18px" }}>
            <RefreshCw size={16} className="spin" />
            <span>
              Background synchronization in progress ({Object.keys(indexedMap).length}{" "}
              of {files.length} processed)...
            </span>
          </div>
        )}

        <div className="document-heading">
          <div>
            <h2>Documents</h2>
            <p>{files.length} supported documents found</p>
          </div>
        </div>

        <div className="document-toolbar">
          <div className="search-box">
            <Search size={18} />

            <input
              type="text"
              placeholder="Search documents..."
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
          </div>

          <select
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
          >
            <option value="all">All formats</option>
            <option value="pdf">PDF</option>
            <option value="doc">Google Docs</option>
            <option value="txt">TXT</option>
          </select>
        </div>

        {loading && (
          <div className="document-message">
            <RefreshCw className="spin" size={22} />
            <p>Loading Google Drive documents...</p>
          </div>
        )}

        {error && (
          <div className="document-message error-message">
            <AlertCircle size={22} />
            <p>{error}</p>
            <button className="primary-button" onClick={loadFiles}>
              Retry
            </button>
          </div>
        )}

        {!loading && !error && !connected && (
          <div className="document-message">
            <Cloud size={28} />
            <p>
              Google Drive is not connected yet. Click &ldquo;Connect Google
              Drive&rdquo; above to authorize access.
            </p>
          </div>
        )}

        {!loading && !error && connected && filteredFiles.length === 0 && (
          <div className="document-message">
            <File size={28} />
            <p>No matching documents found.</p>
          </div>
        )}

        {!loading && !error && filteredFiles.length > 0 && (
          <div className="document-table-wrapper">
            <table className="document-table">
              <thead>
                <tr>
                  <th>DOCUMENT</th>
                  <th>FORMAT</th>
                  <th>INDEX STATUS</th>
                  <th>LAST MODIFIED</th>
                  <th>GOOGLE DRIVE</th>
                </tr>
              </thead>

              <tbody>
                {filteredFiles.map((file) => {
                  const indexed = indexedMap[file.id];
                  return (
                    <tr key={file.id}>
                      <td>
                        <div className="document-name">
                          <FileText size={19} />
                          <span>{file.name}</span>
                        </div>
                      </td>

                      <td>
                        <span className="file-type">
                          {getFileType(file.mimeType)}
                        </span>
                      </td>

                      <td>
                        {indexed ? (
                          <span
                            className={`status-badge ${
                              indexed.sync_status === "synced"
                                ? "badge-synced"
                                : "badge-failed"
                            }`}
                          >
                            {indexed.sync_status}
                          </span>
                        ) : (
                          <span className="status-badge badge-pending">
                            pending sync
                          </span>
                        )}
                      </td>

                      <td className="date-cell">
                        {formatDate(file.modifiedTime)}
                      </td>

                      <td>
                        {file.webViewLink && (
                          <a
                            href={file.webViewLink}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="drive-link"
                          >
                            Open <ExternalLink size={14} />
                          </a>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}

export default KnowledgeSources;
