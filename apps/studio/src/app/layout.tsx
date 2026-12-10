import { useState } from "react"
import { NavLink, Outlet } from "react-router-dom"

import {
  Activity,
  LayoutDashboard,
  ChartNoAxesCombined,
  ChartColumn,
  Database,
  Hospital,
  Waypoints,
  Menu,
  Users,
  Workflow,
} from "lucide-react"

import { ModeToggle } from "@/components/mode-toggle"
import { Button } from "@/components/ui/button"

const navigation = [
  {
    title: "WORKSPACE",
    items: [
      {
        name: "Overview",
        path: "/",
        icon: LayoutDashboard,
      },
      {
        name: "Patient Course",
        path: "/patients",
        icon: Users,
      },
    ],
  },
  {
    title: "DATA LAB",
    items: [
      { name: "Feature Engineering", path: "/features", icon: Database },
      { name: "Hospital Data", path: "/hospital-data", icon: Hospital },
    ],
  },
  {
    title: "MODEL LAB",
    items: [
      { name: "Algorithm Lab", path: "/algorithms", icon: Workflow },
      { name: "Training Center", path: "/training", icon: Activity },
      { name: "Evaluation", path: "/evaluation", icon: ChartNoAxesCombined },
      { name: "Benchmark Center", path: "/benchmark", icon: ChartColumn },
    ],
  },
  {
    title: "SIMULATION",
    items: [
      { name: "Simulation Lab", path: "/simulation", icon: Waypoints },
    ],
  },
]

export default function Layout() {
  const [collapsed, setCollapsed] = useState(false)

  return (
    <div className="flex min-h-screen bg-background text-foreground">
      <aside
        className="sticky top-0 flex h-screen shrink-0 flex-col border-r border-border bg-sidebar transition-all"
        style={{ width: collapsed ? 64 : 224 }}
      >
        <div className="flex h-16 items-center gap-3 p-4">
          <div className="size-3 shrink-0 rounded-full bg-red-600" />

          {!collapsed && (
            <div>
              <div className="text-sm font-semibold">
                MWM Studio
              </div>
              <div className="text-[10px] text-muted-foreground">
                Medical World Model
              </div>
            </div>
          )}
        </div>

        <nav className="min-h-0 flex-1 overflow-y-auto px-2">
          {navigation.map((group) => (
            <div key={group.title} className="mb-6">
              {!collapsed && (
                <div className="mb-2 px-3 text-[10px] tracking-wider text-muted-foreground">
                  {group.title}
                </div>
              )}

              {group.items.map((item) => (
                <NavLink
                  key={item.path}
                  to={item.path}
                  end={item.path === "/"}
                  title={item.name}
                  className={({ isActive }) =>
                    `mb-1 flex items-center gap-3 rounded px-3 py-2.5 text-sm ${
                      isActive
                        ? "bg-sidebar-accent font-medium text-sidebar-accent-foreground"
                        : "text-muted-foreground hover:bg-sidebar-accent/70 hover:text-foreground"
                    }`
                  }
                >
                  <item.icon size={16} />
                  {!collapsed && item.name}
                </NavLink>
              ))}
            </div>
          ))}
        </nav>

        {!collapsed && (
          <div className="p-4 text-[10px] text-muted-foreground">
            DR.SEEK · V0.1
            <br />
            RESEARCH ONLY
          </div>
        )}
      </aside>

      <div className="min-w-0 flex-1">
        <header className="flex h-12 items-center justify-between border-b border-border bg-card px-5">
          <div className="flex items-center gap-4">
            <Button
              variant="ghost"
              size="icon-sm"
              aria-label="Toggle sidebar"
              onClick={() => setCollapsed((value) => !value)}
            >
              <Menu />
            </Button>

            <span className="text-xs text-muted-foreground">
              Medical World Model / Research Studio
            </span>
          </div>

          <ModeToggle />
        </header>

        <main className="p-5 lg:p-7">
          <Outlet />
        </main>
      </div>
    </div>
  )
}
