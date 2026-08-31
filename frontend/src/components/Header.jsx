import { Bell, Search } from "lucide-react";

function Header() {
  return (
    <header className="header">
      <div className="header-search">
        <Search size={18} />
        <input
          type="text"
          placeholder="Search papers, topics, methods..."
        />
      </div>

      <div className="header-right">
        <button className="icon-button">
          <Bell size={19} />
        </button>

        <div className="profile">
          <div className="avatar">D</div>

          <div className="profile-text">
            <strong>Diya</strong>
            <span>Researcher</span>
          </div>
        </div>
      </div>
    </header>
  );
}

export default Header;