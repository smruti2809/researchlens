import Sidebar from "./components/Sidebar";
import Header from "./components/Header";
import Dashboard from "./pages/Dashboard";

function App() {
  return (
    <div className="app">
      <Sidebar />

      <div className="main-area">
        <Header />

        <Dashboard />
      </div>
    </div>
  );
}

export default App;