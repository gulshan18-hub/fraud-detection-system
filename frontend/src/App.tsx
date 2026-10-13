import { Routes, Route } from "react-router-dom";
import Dashboard from "./pages/Dashboard";
import SingleTransaction from "./pages/SingleTransaction";
import BatchPrediction from "./pages/BatchPrediction";
import TransactionHistory from "./pages/TransactionHistory";
import TransactionDetail from "./pages/TransactionDetail";
import Analytics from "./pages/Analytics";
import ModelInfo from "./pages/ModelInfo";

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Dashboard />} />
      <Route path="/predict" element={<SingleTransaction />} />
      <Route path="/batch" element={<BatchPrediction />} />
      <Route path="/transactions" element={<TransactionHistory />} />
      <Route path="/transactions/:transactionId" element={<TransactionDetail />} />
      <Route path="/analytics" element={<Analytics />} />
      <Route path="/model" element={<ModelInfo />} />
    </Routes>
  );
}
