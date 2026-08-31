import {
  LayoutDashboard,
  BookOpen,
  Search,
  GitCompare,
  Lightbulb,
} from "lucide-react";

const menuItems = [
  {
    label: "Overview",
    icon: LayoutDashboard,
    active: true,
  },
  {
    label: "Papers",
    icon: BookOpen,
  },
  {
    label: "Ask ResearchLens",
    icon: Search,
  },
  {
    label: "Compare",
    icon: GitCompare,
  },
  {
    label: "Insights",
    icon: Lightbulb,
  },
];

function Sidebar() {
  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand-mark">R</div>

        <div>
          <h2>ResearchLens</h2>
          <span>Research Intelligence</span>
        </div>
      </div>

      <nav className="sidebar-nav">
        {menuItems.map((item) => {
          const Icon = item.icon;

          return (
            <button
              key={item.label}
              className={`nav-item ${item.active ? "active" : ""}`}
            >
              <Icon size={19} />
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="sidebar-bottom">
        <div className="workspace-label">WORKSPACE</div>

        <div className="workspace-card">
          <div className="workspace-icon">D</div>

          <div>
            <strong>Diya's Research</strong>
            <span>Personal workspace</span>
          </div>
        </div>
      </div>
    </aside>
  );
}

export default Sidebar;