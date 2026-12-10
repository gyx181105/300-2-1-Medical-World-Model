import { StrictMode } from "react"
import { createRoot } from "react-dom/client"

import {
  BrowserRouter,
  Routes,
  Route,
  Navigate,
} from "react-router-dom"

import {
  QueryClient,
  QueryClientProvider,
} from "@tanstack/react-query"

import { ThemeProvider } from "@/components/theme-provider"
import Layout from "./app/layout"
import OverviewPage from "./pages/OverviewPage"
import TrainingPage from "./pages/TrainingPage"
import SimulationPage from "./pages/SimulationPage"
import BenchmarkPage from "./pages/BenchmarkPage"
import AlgorithmLab from "./pages/AlgorithmLab"
import PatientCoursePage from "./pages/PatientCoursePage"

import FeatureEngineering from "./pages/FeatureEngineering"
import HospitalDataFeasibility from "./pages/HospitalDataFeasibility"
import "./global.css"

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      staleTime: 1000,
    },
  },
})

createRoot(
  document.getElementById("root")!
).render(
  <StrictMode>
    <ThemeProvider defaultTheme="system" storageKey="mwm-theme">
      <QueryClientProvider client={queryClient}>
        <BrowserRouter>
          <Routes>
            <Route element={<Layout />}>
              <Route index element={<OverviewPage />} />
              <Route path="/patients" element={<PatientCoursePage />} />
              <Route path="/features" element={<FeatureEngineering />} />
              <Route path="/hospital-data" element={<HospitalDataFeasibility />} />
              <Route path="/training" element={<TrainingPage />} />
              <Route
                path="/evaluation"
                element={<TrainingPage evaluationOnly />}
              />
              <Route path="/benchmark" element={<BenchmarkPage />} />
              <Route path="/algorithms" element={<AlgorithmLab />} />
              <Route path="/simulation" element={<SimulationPage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Route>
          </Routes>
        </BrowserRouter>
      </QueryClientProvider>
    </ThemeProvider>
  </StrictMode>
)
