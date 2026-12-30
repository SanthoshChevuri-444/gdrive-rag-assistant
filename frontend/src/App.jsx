
import { Routes, Route, useLocation } from "react-router-dom";

import Sidebar from "./components/Sidebar";

import Dashboard from "./pages/Dashboard";
import KnowledgeSources from "./pages/KnowledgeSources";
import Sync from "./pages/Sync";
import Assistant from "./pages/Assistant";
import Settings from "./pages/Settings";

function App() {
  const location = useLocation();
  const isProd = import.meta.env.PROD;

  const pageTitles = {
    "/": "Dashboard",
    "/sources": "Knowledge Sources",
    "/sync": "Synchronization",
    "/assistant": "AI Assistant",
    "/settings": "Settings",
  };

  return (
    <div className="app-layout">
      <Sidebar />

      <main className="main-content">
        <div className="topbar">
          <span>Workspace / {pageTitles[location.pathname] || "Page"}</span>
          <div className="topbar-status">
            <span className="status-dot"></span>
            {isProd ? "Production environment" : "Development environment"}
          </div>
        </div>

        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/sources" element={<KnowledgeSources />} />
          <Route path="/sync" element={<Sync />} />
          <Route path="/assistant" element={<Assistant />} />
          <Route path="/settings" element={<Settings />} />
        </Routes>
      </main>
    </div>
  );
}

export default App;
