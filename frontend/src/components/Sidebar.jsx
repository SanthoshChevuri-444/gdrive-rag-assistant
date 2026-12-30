
import { NavLink } from "react-router-dom";
import {
  LayoutDashboard,
  FolderOpen,
  RefreshCw,
  MessageSquare,
  Settings,
  BrainCircuit,
} from "lucide-react";

const navigation = [
  {
    name: "Dashboard",
    path: "/",
    icon: LayoutDashboard,
  },
  {
    name: "Knowledge Sources",
    path: "/sources",
    icon: FolderOpen,
  },
  {
    name: "Synchronization",
    path: "/sync",
    icon: RefreshCw,
  },
  {
    name: "AI Assistant",
    path: "/assistant",
    icon: MessageSquare,
  },
  {
    name: "Settings",
    path: "/settings",
    icon: Settings,
  },
];

function Sidebar() {
  const apiUrl = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";
  const isLocal =
    apiUrl.includes("localhost") || apiUrl.includes("127.0.0.1");

  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-icon">
          <BrainCircuit size={25} />
        </div>

        <div>
          <h2>HIGHWATCH</h2>
          <span>AI KNOWLEDGE PLATFORM</span>
        </div>
      </div>

      <div className="nav-section-label">WORKSPACE</div>

      <nav className="navigation">
        {navigation.map((item) => {
          const Icon = item.icon;

          return (
            <NavLink
              key={item.path}
              to={item.path}
              end={item.path === "/"}
              className={({ isActive }) =>
                isActive ? "nav-link active" : "nav-link"
              }
            >
              <Icon size={19} />
              <span>{item.name}</span>
            </NavLink>
          );
        })}
      </nav>

      <div className="sidebar-bottom">
        <div className="system-indicator">
          <span className="status-dot"></span>
          <span>AI Platform</span>
          <span className="online-label">{isLocal ? "LOCAL" : "CLOUD"}</span>
        </div>
        <p>Highwatch AI · v1.0</p>
      </div>
    </aside>
  );
}

export default Sidebar;
