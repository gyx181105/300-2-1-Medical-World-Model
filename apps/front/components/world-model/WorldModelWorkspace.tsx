"use client";

import Image from "next/image";
import { useEffect, useMemo, useRef, useState } from "react";
import { motion, useReducedMotion } from "framer-motion";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  Cell,
  Legend,
  Line,
  Pie,
  PieChart,
  PolarAngleAxis,
  PolarGrid,
  Radar,
  RadarChart,
  ReferenceLine,
  XAxis,
  YAxis,
} from "recharts";
import {
  Activity,
  BookOpenText,
  BrainCircuit,
  CheckCircle2,
  ChevronRight,
  CircleDashed,
  CirclePause,
  Database,
  Gauge,
  GitCompareArrows,
  HeartPulse,
  Orbit,
  Play,
  RefreshCcw,
  ScanHeart,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Stethoscope,
  Target,
  TimerReset,
  TrendingDown,
  UserRound,
  UsersRound,
  Waypoints,
  Zap,
} from "lucide-react";

import {
  getMockSemanticPatientProfile,
  listMockSemanticPatients,
} from "@/lib/world-model-mock";
import type {
  SemanticFact,
  SemanticPatient,
  SemanticPatientProfile,
} from "@/lib/world-model-types";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart";
import { Empty, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "@/components/ui/empty";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Skeleton } from "@/components/ui/skeleton";
import { Progress } from "@/components/ui/progress";
import { Slider } from "@/components/ui/slider";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";

type Horizon = 30 | 90 | 180;
type Intervention = "standard" | "intensive" | "renal" | "lifestyle";
type MetricKey = "hba1c" | "egfr" | "uacr";
type WorkspaceMode = "work" | "demo";

const DEMO_DURATION = 7200;

/** Stable chart layout props — new object identity each render retriggers Recharts store updates (max update depth). */
const TRAJECTORY_MARGIN = { left: 4, right: 18, top: 12, bottom: 2 };
const DRIVER_MARGIN = { left: 4, right: 34, top: 4, bottom: 2 };
const RISK_TIMELINE_MARGIN = { left: 4, right: 14, top: 8, bottom: 2 };
const BODY_SYSTEM_MARGIN = { left: 0, right: 10, top: 8, bottom: 0 };
const DRIVER_X_DOMAIN: [number, number] = [0, 50];
const RISK_Y_DOMAIN: [number, string] = [0, "auto"];
const BODY_Y_DOMAIN: [number, number] = [0, 100];
const TARGET_REFERENCE_LABEL = { value: "目标", fill: "var(--muted-foreground)", fontSize: 10 };
const AXIS_TICK_10 = { fontSize: 10 };

const INTERVENTIONS: Record<Intervention, { label: string; short: string; description: string }> = {
  standard: { label: "维持当前方案", short: "当前方案", description: "维持现有用药与常规随访" },
  intensive: { label: "强化降糖管理", short: "强化降糖", description: "强化降糖方案与两周一次随访" },
  renal: { label: "肾脏保护路径", short: "肾脏保护", description: "肾脏风险复查与保护性干预" },
  lifestyle: { label: "生活方式强化", short: "生活方式", description: "饮食、运动与体重管理计划" },
};

const METRICS: Record<MetricKey, { label: string; unit: string; target: number; direction: "lower" | "higher" }> = {
  hba1c: { label: "HbA1c", unit: "%", target: 7, direction: "lower" },
  egfr: { label: "eGFR", unit: "mL/min/1.73m²", target: 60, direction: "higher" },
  uacr: { label: "UACR", unit: "mg/g", target: 30, direction: "lower" },
};

const TRAJECTORY_CONFIG = {
  baseline: { label: "自然病程", color: "var(--muted-foreground)" },
  intervention: { label: "干预轨迹", color: "var(--primary)" },
} satisfies ChartConfig;

const RISK_CONFIG = {
  baseline: { label: "自然病程", color: "var(--destructive)" },
  intervention: { label: "干预后", color: "var(--chart-2)" },
} satisfies ChartConfig;

const DRIVER_CONFIG = {
  contribution: { label: "风险贡献", color: "var(--primary)" },
} satisfies ChartConfig;

const BODY_SYSTEM_CONFIG = {
  before: { label: "干预前", color: "var(--muted-foreground)" },
  after: { label: "推演状态", color: "var(--primary)" },
} satisfies ChartConfig;

const PLAIN_LANGUAGE_METRICS: Record<MetricKey, { name: string; meaning: string; goal: string }> = {
  hba1c: { name: "近三个月平均血糖", meaning: "越接近目标，长期高血糖造成的损伤通常越小", goal: "一般目标低于 7%" },
  egfr: { name: "肾脏过滤能力", meaning: "数值越高通常表示肾脏过滤血液的能力越好", goal: "60 以上相对理想" },
  uacr: { name: "尿蛋白风险信号", meaning: "数值升高可能提示肾脏已经受到损伤", goal: "一般目标低于 30" },
};

export default function WorldModelWorkspace() {
  const [patients, setPatients] = useState<SemanticPatient[]>([]);
  const [patientId, setPatientId] = useState("");
  const [profile, setProfile] = useState<SemanticPatientProfile>();
  const [horizon, setHorizon] = useState<Horizon>(90);
  const [intervention, setIntervention] = useState<Intervention>("intensive");
  const [adherence, setAdherence] = useState(82);
  const [metric, setMetric] = useState<MetricKey>("hba1c");
  const [mode, setMode] = useState<WorkspaceMode>("demo");
  const [running, setRunning] = useState(false);
  const [demoProgress, setDemoProgress] = useState(0);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const animationFrame = useRef<number | null>(null);
  const animationStartedAt = useRef(0);
  const animationStartedFrom = useRef(0);
  const prefersReducedMotion = useReducedMotion();

  useEffect(() => {
    try {
      const ordered = [...listMockSemanticPatients()].sort(
        (a, b) => riskRank(a.risk_level) - riskRank(b.risk_level),
      );
      setPatients(ordered);
      setPatientId((current) => current || ordered[0]?.id || "");
      setError("");
    } catch (reason: unknown) {
      setError(errorMessage(reason, "数字患者加载失败"));
    }
  }, []);

  useEffect(() => {
    if (!patientId) return;
    try {
      setProfile(getMockSemanticPatientProfile(patientId));
      setError("");
    } catch (reason: unknown) {
      setError(errorMessage(reason, "患者状态加载失败"));
      setProfile(undefined);
    } finally {
      setLoading(false);
    }
  }, [patientId]);

  const simulation = useMemo(
    () => profile ? simulate(profile, horizon, intervention, adherence) : undefined,
    [profile, horizon, intervention, adherence],
  );
  const modeToggleValue = useMemo(() => [mode], [mode]);
  const horizonToggleValue = useMemo(() => [String(horizon)], [horizon]);

  const progressFactor = mode === "demo" ? demoProgress / 100 : 1;
  const visibleStep = simulation
    ? Math.min(simulation.trajectory.length - 1, Math.floor(progressFactor * (simulation.trajectory.length - 1)))
    : 0;
  const displayState = useMemo(() => {
    if (!simulation) return undefined;
    return {
      hba1c: round(lerp(simulation.initial.hba1c, simulation.final.hba1c, progressFactor), 1),
      egfr: round(lerp(simulation.initial.egfr, simulation.final.egfr, progressFactor), 0),
      uacr: round(lerp(simulation.initial.uacr, simulation.final.uacr, progressFactor), 0),
    };
  }, [simulation, progressFactor]);
  const displayRisk = simulation
    ? Math.round(lerp(simulation.baselineRisk, simulation.interventionRisk, progressFactor))
    : 0;
  const currentDay = Math.round(horizon * progressFactor);
  const trajectoryDomain = useMemo(
    () => (simulation ? metricDomain(metric, simulation.trajectory) : BODY_Y_DOMAIN),
    [metric, simulation],
  );
  const trajectoryData = useMemo(() => {
    const source = mode === "demo"
      ? simulation?.trajectory.slice(0, visibleStep + 1) ?? []
      : simulation?.trajectory ?? [];
    const band = metric === "hba1c" ? 0.28 : metric === "egfr" ? 3.5 : 6;
    return source.map((point) => {
      const value = Number(point[`${metric}Intervention`]);
      return { ...point, confidenceBand: [round(value - band, 1), round(value + band, 1)] as [number, number] };
    });
  }, [mode, metric, simulation, visibleStep]);
  const radarData = useMemo(
    () => simulation?.radar.map((point) => ({
      ...point,
      current: round(lerp(point.baseline, point.intervention, progressFactor), 0),
    })) ?? [],
    [simulation, progressFactor],
  );
  const riskTimelineData = useMemo(
    () => (mode === "demo"
      ? simulation?.riskTimeline.slice(0, visibleStep + 1) ?? []
      : simulation?.riskTimeline ?? []),
    [mode, simulation, visibleStep],
  );
  const bodySystemData = useMemo(
    () => (simulation ? buildBodySystemData(simulation, progressFactor) : []),
    [simulation, progressFactor],
  );

  useEffect(() => () => {
    if (animationFrame.current !== null) cancelAnimationFrame(animationFrame.current);
  }, []);

  function animateDemo(timestamp: number) {
    if (!animationStartedAt.current) animationStartedAt.current = timestamp;
    const elapsed = timestamp - animationStartedAt.current;
    const remaining = 100 - animationStartedFrom.current;
    const next = Math.min(100, animationStartedFrom.current + (elapsed / DEMO_DURATION) * remaining);
    // Integer steps only: float-per-frame updates + Recharts nested store dispatches hit max update depth.
    const rounded = next >= 100 ? 100 : Math.floor(next);
    setDemoProgress((prev) => (prev === rounded ? prev : rounded));
    if (next < 100) {
      animationFrame.current = requestAnimationFrame(animateDemo);
      return;
    }
    animationFrame.current = null;
    animationStartedAt.current = 0;
    setRunning(false);
  }

  function runSimulation() {
    // Work mode already shows the full result; give a short recompute flash.
    if (mode === "work") {
      setRunning(true);
      window.setTimeout(() => setRunning(false), 900);
      return;
    }
    if (prefersReducedMotion) {
      setDemoProgress(100);
      setRunning(false);
      return;
    }
    if (animationFrame.current !== null) cancelAnimationFrame(animationFrame.current);
    const startFrom = demoProgress >= 100 ? 0 : demoProgress;
    animationStartedFrom.current = startFrom;
    animationStartedAt.current = 0;
    setDemoProgress(startFrom);
    setRunning(true);
    animationFrame.current = requestAnimationFrame(animateDemo);
  }

  function pauseSimulation() {
    if (animationFrame.current !== null) cancelAnimationFrame(animationFrame.current);
    animationFrame.current = null;
    animationStartedAt.current = 0;
    setRunning(false);
  }

  function resetSimulation() {
    pauseSimulation();
    setDemoProgress(0);
  }

  function changeMode(nextMode: WorkspaceMode) {
    setMode(nextMode);
    pauseSimulation();
    setDemoProgress(nextMode === "demo" ? 0 : 100);
  }

  if (error && patients.length === 0) {
    return <Empty className="flex-1 border-0"><EmptyHeader><EmptyMedia variant="icon"><Orbit /></EmptyMedia><EmptyTitle>世界模型工作台加载失败</EmptyTitle><EmptyDescription>{error}</EmptyDescription></EmptyHeader></Empty>;
  }

  return (
    <div className={cn("-mx-3 -my-6 flex min-h-[calc(100vh-7.5rem)] flex-col overflow-hidden bg-background sm:-mx-5 lg:-mx-6 xl:-mx-8", mode === "demo" && "world-model-demo")}>
      <header className="flex shrink-0 items-center justify-between border-b bg-card px-5 py-3">
        <div className="flex items-center gap-3">
          <div className="flex size-9 items-center justify-center rounded-md bg-primary text-primary-foreground"><Orbit /></div>
          <div>
            <div className="flex items-center gap-2"><h1 className="text-base font-semibold">医疗世界模型</h1><Badge variant="outline">Digital Patient</Badge><Badge variant="secondary">研究模拟</Badge></div>
            <p className="text-xs text-muted-foreground">患者状态空间 · 未来轨迹 · 反事实干预</p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <ToggleGroup
            variant="outline"
            spacing={0}
            size="sm"
            aria-label="世界模型显示模式"
            value={modeToggleValue}
            onValueChange={(next) => {
              const selected = next[0];
              if ((selected === "work" || selected === "demo") && selected !== mode) {
                changeMode(selected);
              }
            }}
          >
            <ToggleGroupItem value="work">工作模式</ToggleGroupItem>
            <ToggleGroupItem value="demo"><Sparkles />演示模式</ToggleGroupItem>
          </ToggleGroup>
          <Badge variant="outline"><CircleDashed className={cn("mr-1 size-3", running && "animate-spin")} />WM-DM-0.8 · 置信校准 92.4%</Badge>
          {mode === "demo" && (
            <Tooltip>
              <TooltipTrigger render={<Button variant="outline" size="icon-sm" aria-label="重置推演" disabled={!profile} onClick={resetSimulation}><RefreshCcw /></Button>} />
              <TooltipContent>重置推演</TooltipContent>
            </Tooltip>
          )}
          <Button
            type="button"
            size="sm"
            disabled={!profile}
            onClick={() => {
              if (running) pauseSimulation();
              else runSimulation();
            }}
          >
            {running ? <CirclePause data-icon="inline-start" /> : <Play data-icon="inline-start" />}
            {running ? "暂停推演" : demoProgress > 0 && demoProgress < 100 ? "继续推演" : "运行推演"}
          </Button>
        </div>
      </header>

      <section className="grid shrink-0 grid-cols-[minmax(220px,1fr)_1fr_1.2fr_1.2fr] border-b bg-card">
        <Control label="数字患者" icon={UserRound}>
          <Select value={patientId} onValueChange={(value) => setPatientId(String(value))}>
            <SelectTrigger className="w-full"><SelectValue>{profile?.patient.name ?? "选择患者"}</SelectValue></SelectTrigger>
            <SelectContent align="start"><SelectGroup>{patients.map((patient) => <SelectItem key={patient.id} value={patient.id}>{patient.name} · {patient.patient_no} · {riskLabel(patient.risk_level)}</SelectItem>)}</SelectGroup></SelectContent>
          </Select>
        </Control>
        <Control label="预测窗口" icon={Waypoints}>
          <ToggleGroup
            variant="outline"
            spacing={0}
            size="sm"
            className="w-full"
            value={horizonToggleValue}
            onValueChange={(next) => {
              const selected = Number(next[0]);
              if (
                (selected === 30 || selected === 90 || selected === 180) &&
                selected !== horizon
              ) {
                setHorizon(selected);
              }
            }}
          >
            {([30, 90, 180] as Horizon[]).map((value) => (
              <ToggleGroupItem key={value} className="flex-1" value={String(value)}>
                {value} 天
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
        </Control>
        <Control label="反事实干预" icon={GitCompareArrows}>
          <Select value={intervention} onValueChange={(value) => setIntervention(value as Intervention)}>
            <SelectTrigger className="w-full"><SelectValue>{INTERVENTIONS[intervention].label}</SelectValue></SelectTrigger>
            <SelectContent align="start"><SelectGroup>{(Object.keys(INTERVENTIONS) as Intervention[]).map((key) => <SelectItem key={key} value={key}>{INTERVENTIONS[key].label}</SelectItem>)}</SelectGroup></SelectContent>
          </Select>
        </Control>
        <Control label={`预计依从性 ${adherence}%`} icon={Gauge}>
          <div className="flex h-8 items-center gap-3"><span className="text-[11px] text-muted-foreground">50%</span><Slider min={50} max={100} step={1} value={adherence} onValueChange={(value) => { const next = Array.isArray(value) ? Number(value[0]) : Number(value); if (Number.isFinite(next) && next !== adherence) setAdherence(next); }} /><span className="text-[11px] text-muted-foreground">100%</span></div>
        </Control>
      </section>

      {mode === "demo" && simulation && (
        <DemoTimeline
          progress={demoProgress}
          day={currentDay}
          horizon={horizon}
          running={running}
          onChange={(value) => {
            pauseSimulation();
            setDemoProgress(value);
          }}
        />
      )}

      <div className="min-h-0 flex-1 overflow-y-auto p-4">
        {loading || !profile || !simulation ? <WorldModelSkeleton /> : (
          <div className="flex w-full flex-col gap-4">
            <PlainLanguageStory
              intervention={intervention}
              horizon={horizon}
              progress={progressFactor}
              initial={simulation.initial}
              current={displayState ?? simulation.final}
              baselineRisk={simulation.baselineRisk}
              currentRisk={displayRisk}
              confidence={simulation.confidence}
            />

            <section className="grid grid-cols-4 overflow-hidden rounded-md border bg-card">
              <ForecastMetric label={mode === "demo" ? "当前推演风险" : "综合恶化风险"} value={`${displayRisk}%`} previous={`${simulation.baselineRisk}%`} delta={displayRisk - simulation.baselineRisk} unit="风险变化" emphasis />
              <ForecastMetric label="预测 HbA1c" value={`${displayState?.hba1c}%`} previous={`${simulation.initial.hba1c}%`} delta={(displayState?.hba1c ?? 0) - simulation.initial.hba1c} unit="百分点" />
              <ForecastMetric label="预测 eGFR" value={displayState?.egfr ?? simulation.final.egfr} previous={simulation.initial.egfr} delta={(displayState?.egfr ?? 0) - simulation.initial.egfr} unit="mL/min" />
              <ForecastMetric label="模型可信度" value={`${simulation.confidence}%`} previous={`${simulation.coverage}%`} unit="数据覆盖" />
            </section>

            <div className="grid grid-cols-[260px_minmax(0,1fr)] items-stretch gap-4">
              <DigitalTwinPanel patient={profile.patient} facts={profile.facts} mode={mode} progress={demoProgress} day={currentDay} state={displayState ?? simulation.final} risk={displayRisk} running={running} />

              <div className="flex min-w-0 flex-col gap-4">
                <div className="grid grid-cols-[minmax(0,1.55fr)_minmax(320px,0.65fr)] gap-4">
              <Panel title="未来临床轨迹" icon={Activity} meta={`${horizon} 天 · ${INTERVENTIONS[intervention].short}`} action={<Tabs value={metric} onValueChange={(value) => { if (value === "hba1c" || value === "egfr" || value === "uacr") setMetric(value); }}><TabsList variant="line">{(Object.keys(METRICS) as MetricKey[]).map((key) => <TabsTrigger key={key} value={key}>{METRICS[key].label}</TabsTrigger>)}</TabsList></Tabs>}>
                    <ChartContainer config={TRAJECTORY_CONFIG} className="h-64 w-full">
                      <ComposedChart data={trajectoryData} margin={TRAJECTORY_MARGIN} accessibilityLayer>
                        <CartesianGrid vertical={false} />
                        <XAxis dataKey="label" tickLine={false} axisLine={false} tickMargin={8} />
                        <YAxis domain={trajectoryDomain} tickLine={false} axisLine={false} width={36} />
                        <ReferenceLine y={METRICS[metric].target} stroke="var(--border)" strokeDasharray="4 4" label={TARGET_REFERENCE_LABEL} />
                        <ChartTooltip cursor={false} content={<ChartTooltipContent indicator="line" />} />
                        <Legend verticalAlign="top" align="right" height={26} />
                        <Area dataKey="confidenceBand" name="可信区间" stroke="none" fill="var(--color-intervention)" fillOpacity={0.1} legendType="none" isAnimationActive={false} />
                        <Line dataKey={`${metric}Baseline`} name="自然病程" type="monotone" stroke="var(--color-baseline)" strokeWidth={2} strokeDasharray="5 4" dot={false} isAnimationActive={false} />
                        <Line dataKey={`${metric}Intervention`} name="干预轨迹" type="monotone" stroke="var(--color-intervention)" strokeWidth={2.5} dot={{ r: 2 }} isAnimationActive={false} />
                      </ComposedChart>
                </ChartContainer>
                <div className="grid grid-cols-3 border-t">
                  <MiniMetric label="初始状态" value={`${simulation.initial[metric]} ${METRICS[metric].unit}`} />
                  <MiniMetric label="自然病程" value={`${simulation.baselineFinal[metric]} ${METRICS[metric].unit}`} />
                  <MiniMetric label="干预后" value={`${simulation.final[metric]} ${METRICS[metric].unit}`} emphasis />
                </div>
              </Panel>

              <Panel title="未来状态摘要" icon={BrainCircuit} meta={`T+${horizon}d`}>
                <div className="flex flex-col gap-3">
                    <StateTransition revealed status="observed" time="当前" title={stateTitle(simulation.initial)} detail={`HbA1c ${simulation.initial.hba1c}% · eGFR ${simulation.initial.egfr} · UACR ${simulation.initial.uacr}`} />
                    <StateTransition revealed={mode === "work" || demoProgress >= 8} status="action" time="T+1d" title={INTERVENTIONS[intervention].label} detail={`${INTERVENTIONS[intervention].description} · 依从性 ${adherence}%`} />
                    <StateTransition revealed={mode === "work" || demoProgress >= 48} status="predicted" time={`T+${Math.round(horizon / 2)}d`} title={simulation.midState} detail={`阶段响应概率 ${simulation.responseProbability}%`} />
                    <StateTransition revealed={mode === "work" || demoProgress >= 94} status="outcome" time={`T+${horizon}d`} title={simulation.futureState} detail={`综合恶化风险 ${simulation.interventionRisk}% · 可信度 ${simulation.confidence}%`} />
                </div>
                <div className="mt-3 border-t pt-3 text-[11px] leading-5 text-muted-foreground">推演依据：{simulation.evidenceCount} 条临床证据、{profile.facts.length} 项语义事实、4 条确定性规则。</div>
              </Panel>
                </div>

                <div className="grid grid-cols-[0.9fr_1.1fr_1.1fr] gap-4">
              <Panel title="多风险状态空间" icon={ScanHeart} meta="自然病程 / 干预后">
                <ChartContainer config={RISK_CONFIG} className="h-52 w-full">
                      <RadarChart data={radarData} accessibilityLayer outerRadius="72%">
                    <PolarGrid />
                    <PolarAngleAxis dataKey="risk" tick={AXIS_TICK_10} />
                    <ChartTooltip content={<ChartTooltipContent />} />
                    <Radar dataKey="baseline" name="自然病程" stroke="var(--color-baseline)" fill="var(--color-baseline)" fillOpacity={0.12} isAnimationActive={false} />
                        <Radar dataKey={mode === "demo" ? "current" : "intervention"} name="干预后" stroke="var(--color-intervention)" fill="var(--color-intervention)" fillOpacity={0.18} isAnimationActive={false} />
                  </RadarChart>
                </ChartContainer>
              </Panel>

              <Panel title="因果驱动因素" icon={Waypoints} meta="风险贡献分解">
                    {mode === "demo" ? <CausalFlow intervention={intervention} progress={demoProgress} state={displayState ?? simulation.final} riskReduction={simulation.baselineRisk - displayRisk} /> : <ChartContainer config={DRIVER_CONFIG} className="h-52 w-full">
                      <BarChart data={simulation.drivers} layout="vertical" margin={DRIVER_MARGIN} accessibilityLayer>
                    <CartesianGrid horizontal={false} />
                    <XAxis type="number" hide domain={DRIVER_X_DOMAIN} />
                    <YAxis dataKey="name" type="category" tickLine={false} axisLine={false} width={86} tick={AXIS_TICK_10} />
                    <ChartTooltip cursor={false} content={<ChartTooltipContent indicator="line" />} />
                    <Bar dataKey="contribution" fill="var(--color-contribution)" radius={3} barSize={15} isAnimationActive={false} />
                      </BarChart>
                    </ChartContainer>}
              </Panel>

              <Panel title="风险时间窗" icon={ShieldAlert} meta="事件发生概率">
                <ChartContainer config={RISK_CONFIG} className="h-52 w-full">
                      <AreaChart data={riskTimelineData} margin={RISK_TIMELINE_MARGIN} accessibilityLayer>
                    <CartesianGrid vertical={false} />
                    <XAxis dataKey="label" tickLine={false} axisLine={false} />
                    <YAxis domain={RISK_Y_DOMAIN} tickLine={false} axisLine={false} width={30} unit="%" />
                    <ChartTooltip cursor={false} content={<ChartTooltipContent indicator="line" />} />
                    <Area dataKey="baseline" name="自然病程" type="monotone" stroke="var(--color-baseline)" fill="var(--color-baseline)" fillOpacity={0.08} isAnimationActive={false} />
                    <Area dataKey="intervention" name="干预后" type="monotone" stroke="var(--color-intervention)" fill="var(--color-intervention)" fillOpacity={0.14} isAnimationActive={false} />
                  </AreaChart>
                </ChartContainer>
              </Panel>
                </div>
              </div>
            </div>

            <div className="grid grid-cols-[0.72fr_1.18fr_1.1fr] gap-4">
              <Panel title="风险下降有多少" icon={ShieldCheck} meta="越低越好">
                <RiskReductionGauge baseline={simulation.baselineRisk} current={displayRisk} />
              </Panel>

              <Panel title="离健康目标还有多远" icon={Target} meta="三项核心指标">
                <TargetProgress state={displayState ?? simulation.final} />
              </Panel>

              <Panel title="身体系统响应" icon={UsersRound} meta="干预前 / 当前推演">
                <ChartContainer config={BODY_SYSTEM_CONFIG} className="h-56 w-full">
                  <BarChart data={bodySystemData} margin={BODY_SYSTEM_MARGIN} accessibilityLayer>
                    <CartesianGrid vertical={false} />
                    <XAxis dataKey="system" tickLine={false} axisLine={false} tick={AXIS_TICK_10} />
                    <YAxis domain={BODY_Y_DOMAIN} tickLine={false} axisLine={false} width={28} />
                    <ChartTooltip cursor={false} content={<ChartTooltipContent />} />
                    <Bar dataKey="before" name="干预前" fill="var(--color-before)" radius={3} barSize={15} isAnimationActive={false} />
                    <Bar dataKey="after" name="推演状态" fill="var(--color-after)" radius={3} barSize={15} isAnimationActive={false} />
                  </BarChart>
                </ChartContainer>
              </Panel>
            </div>

            <PlainLanguageGuide confidence={simulation.confidence} evidenceCount={simulation.evidenceCount} />

            <Panel title="干预方案模拟排名" icon={GitCompareArrows} meta="相同患者状态与预测窗口 · 研究模拟">
              <ScenarioTable rows={simulation.scenarios} active={intervention} onSelect={setIntervention} />
            </Panel>
          </div>
        )}
      </div>
    </div>
  );
}

function Control({ label, icon: Icon, children }: { label: string; icon: typeof Orbit; children: React.ReactNode }) {
  return <div className="border-r px-4 py-2.5 last:border-r-0"><div className="mb-1.5 flex items-center gap-1.5 text-[11px] text-muted-foreground"><Icon className="size-3.5" />{label}</div>{children}</div>;
}

function DemoTimeline({ progress, day, horizon, running, onChange }: { progress: number; day: number; horizon: Horizon; running: boolean; onChange: (value: number) => void }) {
  const stage = progress < 8 ? "状态初始化" : progress < 48 ? "干预作用中" : progress < 94 ? "未来状态生成" : "推演完成";
  return (
    <section className="grid shrink-0 grid-cols-[160px_minmax(0,1fr)_190px] items-center gap-4 border-b bg-card px-5 py-2.5">
      <div className="flex items-center gap-2">
        <div className={cn("flex size-8 items-center justify-center rounded-md border bg-background text-primary", running && "world-model-signal")}><TimerReset className="size-4" /></div>
        <div><div className="text-[10px] text-muted-foreground">统一推演时钟</div><div className="text-sm font-semibold tabular-nums">T+{day}d <span className="font-normal text-muted-foreground">/ {horizon}d</span></div></div>
      </div>
      <div className="flex min-w-0 flex-col gap-2">
        <Slider aria-label="推演时间轴" min={0} max={100} step={1} value={Math.round(progress)} onValueChange={(value) => { const next = Math.round(Number(Array.isArray(value) ? value[0] : value)); if (Number.isFinite(next) && next !== Math.round(progress)) onChange(next); }} />
        <div className="grid grid-cols-4 text-[9px] text-muted-foreground"><span>当前状态</span><span className="text-center">干预响应</span><span className="text-center">状态转移</span><span className="text-right">未来结果</span></div>
      </div>
      <div className="flex items-center justify-end gap-2"><Badge variant={progress >= 100 ? "secondary" : "outline"}>{running ? "实时计算" : stage}</Badge><span className="w-10 text-right font-mono text-xs tabular-nums">{Math.round(progress)}%</span></div>
    </section>
  );
}

function DigitalTwinPanel({ patient, facts, mode, progress, day, state, risk, running }: { patient: SemanticPatient; facts: SemanticFact[]; mode: WorkspaceMode; progress: number; day: number; state: { hba1c: number; egfr: number; uacr: number }; risk: number; running: boolean }) {
  const evidenceCount = facts.reduce((sum, fact) => sum + fact.evidences.length, 0);
  const demo = mode === "demo";
  return (
    <section className={cn("flex min-h-[598px] flex-col overflow-hidden rounded-md border bg-card", demo && "world-model-twin-panel")}>
      <header className="flex min-h-10 items-center justify-between border-b px-3 py-1.5">
        <div className="flex items-center gap-2">
          <HeartPulse className="size-4 text-primary" />
          <h2 className="text-sm font-semibold">数字患者孪生体</h2>
        </div>
        <Badge variant="outline"><span className={cn("mr-1 size-1.5 rounded-full bg-primary", running && "animate-pulse")} />{demo ? `T+${day}d` : "实时同步"}</Badge>
      </header>

      <div className="px-3 py-3">
        <div className="flex items-center justify-between gap-2">
          <div className="min-w-0">
            <div className="truncate text-base font-semibold">{patient.name}</div>
            <div className="mt-0.5 text-[10px] text-muted-foreground">{patient.patient_no} · {patient.gender} · {ageOf(patient.birth_date)} 岁</div>
          </div>
          <RiskBadge level={patient.risk_level} />
        </div>
        <div className="mt-2 line-clamp-2 text-[11px] leading-4 text-muted-foreground">{patient.primary_diagnosis}</div>
      </div>

      <div className={cn("relative flex min-h-[390px] flex-1 items-center justify-center overflow-hidden border-y bg-muted/20 px-2 py-3", demo && "world-model-body-stage")}>
        <div className="absolute inset-x-5 top-1/2 border-t border-dashed border-border/80" />
        <div className="absolute inset-y-5 left-1/2 border-l border-dashed border-border/80" />
        {demo && <div className="world-model-body-orbit" />}
        <Image
          src={demo ? "/world-model/digital-human-fullbody-demo.png" : "/world-model/digital-human-fullbody.png"}
          alt="完整站立姿态的医疗数字患者孪生体"
          width={240}
          height={360}
          priority
          className={cn("relative z-10 h-auto max-h-[430px] w-auto max-w-full object-contain", demo && "world-model-body-image")}
        />
        {demo && <>
          <motion.div className="world-model-scan-beam" animate={{ top: running ? ["4%", "92%"] : `${clamp(progress, 4, 92)}%` }} transition={{ duration: 2.4, repeat: running ? Infinity : 0, ease: "linear" }} />
          <BodyAnnotation side="left" top="22%" label="代谢状态" value={`HbA1c ${state.hba1c}%`} active={progress >= 12} />
          <BodyAnnotation side="right" top="46%" label="肾功能状态" value={`eGFR ${state.egfr}`} active={progress >= 34} />
          <BodyAnnotation side="left" top="63%" label="肾损伤标志" value={`UACR ${state.uacr}`} active={progress >= 56} />
          <div className={cn("absolute left-1/2 top-[43%] z-20 size-9 -translate-x-1/2 rounded-full border border-primary/60", running && "world-model-organ-pulse")} />
        </>}
        <div className="absolute left-3 top-3 font-mono text-[9px] text-muted-foreground">WM BODY / 01</div>
        <div className="absolute bottom-3 right-3 text-[9px] text-muted-foreground">{demo ? `综合风险 ${risk}%` : "全身状态映射"}</div>
      </div>

      <div className="grid grid-cols-2">
        <MiniMetric label="状态变量" value={`${facts.length} 项`} />
        <MiniMetric label="证据同步" value={`${evidenceCount} 条`} emphasis />
      </div>
    </section>
  );
}

function BodyAnnotation({ side, top, label, value, active }: { side: "left" | "right"; top: string; label: string; value: string; active: boolean }) {
  return (
    <motion.div
      className={cn("absolute z-20 w-[88px]", side === "left" ? "left-2 text-left" : "right-2 text-right")}
      style={{ top }}
      initial={false}
      animate={{ opacity: active ? 1 : 0.34, x: active ? 0 : side === "left" ? -6 : 6 }}
    >
      <div className="text-[8px] text-muted-foreground">{label}</div>
      <div className="mt-0.5 text-[10px] font-semibold tabular-nums text-primary">{value}</div>
      <div className={cn("mt-1 h-px bg-primary/55", side === "left" ? "origin-left" : "origin-right")} />
    </motion.div>
  );
}

function CausalFlow({ intervention, progress, state, riskReduction }: { intervention: Intervention; progress: number; state: { hba1c: number; egfr: number; uacr: number }; riskReduction: number }) {
  const nodes = [
    { icon: Zap, label: INTERVENTIONS[intervention].short, value: "干预输入", at: 8 },
    { icon: Activity, label: `HbA1c ${state.hba1c}%`, value: "代谢响应", at: 32 },
    { icon: ScanHeart, label: `eGFR ${state.egfr}`, value: "器官状态", at: 56 },
    { icon: TrendingDown, label: `-${Math.max(0, riskReduction)} pp`, value: "风险结果", at: 82 },
  ];
  return (
    <div className="flex h-52 items-center px-1">
      {nodes.map((node, index) => {
        const Icon = node.icon;
        const active = progress >= node.at;
        return (
          <div key={node.value} className="contents">
            <motion.div className={cn("flex w-[22%] flex-col items-center text-center", active ? "text-primary" : "text-muted-foreground")} animate={{ opacity: active ? 1 : 0.34, y: active ? 0 : 4 }}>
              <div className={cn("flex size-11 items-center justify-center rounded-md border bg-background", active && "world-model-flow-node")}><Icon className="size-5" /></div>
              <div className="mt-2 text-[10px] font-semibold leading-4">{node.label}</div>
              <div className="text-[9px] text-muted-foreground">{node.value}</div>
            </motion.div>
            {index < nodes.length - 1 && <div className="relative h-px flex-1 overflow-hidden bg-border"><motion.div className="absolute inset-y-0 left-0 bg-primary" animate={{ width: progress >= nodes[index + 1].at ? "100%" : "0%" }} transition={{ duration: 0.5 }} /></div>}
          </div>
        );
      })}
    </div>
  );
}

function PlainLanguageStory({ intervention, horizon, progress, initial, current, baselineRisk, currentRisk, confidence }: { intervention: Intervention; horizon: Horizon; progress: number; initial: { hba1c: number; egfr: number; uacr: number }; current: { hba1c: number; egfr: number; uacr: number }; baselineRisk: number; currentRisk: number; confidence: number }) {
  const steps = [
    {
      icon: Stethoscope,
      eyebrow: "1 · 先看现在",
      title: stateTitle(initial),
      detail: `平均血糖 ${initial.hba1c}% ，肾功能 ${initial.egfr}，尿蛋白信号 ${initial.uacr}。`,
    },
    {
      icon: Zap,
      eyebrow: "2 · 假设采取行动",
      title: INTERVENTIONS[intervention].label,
      detail: INTERVENTIONS[intervention].description,
    },
    {
      icon: TrendingDown,
      eyebrow: `3 · 模拟 ${Math.round(horizon * progress)} 天后`,
      title: currentRisk < baselineRisk ? `恶化风险预计下降 ${baselineRisk - currentRisk} 个百分点` : "正在建立未来状态",
      detail: `平均血糖约 ${current.hba1c}%，肾功能约 ${current.egfr}，尿蛋白信号约 ${current.uacr}。`,
    },
  ];
  return (
    <section className="grid grid-cols-[250px_repeat(3,minmax(0,1fr))] overflow-hidden rounded-md border bg-card">
      <div className="border-r p-4">
        <div className="flex items-center gap-2 text-primary"><BookOpenText className="size-4" /><span className="text-[11px] font-semibold">普通人解读</span></div>
        <h2 className="mt-2 text-base font-semibold">世界模型在做什么？</h2>
        <p className="mt-1 text-[11px] leading-5 text-muted-foreground">它把患者当前信息组成一个“数字替身”，再比较不干预与采取不同措施后，未来可能出现的变化。</p>
      </div>
      {steps.map((step, index) => {
        const Icon = step.icon;
        return (
          <motion.div key={step.eyebrow} className="border-r p-4 last:border-r-0" animate={{ opacity: progress >= index * 0.28 ? 1 : 0.38 }}>
            <div className="flex items-center gap-2 text-[10px] text-muted-foreground"><Icon className="size-3.5" />{step.eyebrow}</div>
            <div className="mt-2 text-sm font-semibold leading-5">{step.title}</div>
            <p className="mt-1 text-[10px] leading-4 text-muted-foreground">{step.detail}</p>
            {index === 2 && <Badge className="mt-2" variant="outline">模型把握度 {confidence}%</Badge>}
          </motion.div>
        );
      })}
    </section>
  );
}

function RiskReductionGauge({ baseline, current }: { baseline: number; current: number }) {
  const reduction = Math.max(0, baseline - current);
  const relativeReduction = baseline > 0 ? Math.round((reduction / baseline) * 100) : 0;
  const data = [
    { name: "当前风险", value: current, fill: "var(--destructive)" },
    { name: "未发生部分", value: Math.max(0, 100 - current), fill: "var(--muted)" },
  ];
  const config = {
    current: { label: "当前风险", color: "var(--destructive)" },
    remainder: { label: "其余", color: "var(--muted)" },
  } satisfies ChartConfig;
  return (
    <div className="grid h-56 grid-cols-[150px_minmax(0,1fr)] items-center gap-2">
      <div className="relative h-40 w-40">
        <ChartContainer config={config} className="size-40">
          <PieChart accessibilityLayer>
            <Pie data={data} dataKey="value" nameKey="name" innerRadius={52} outerRadius={70} startAngle={90} endAngle={-270} stroke="none" isAnimationActive={false}>
              {data.map((entry) => <Cell key={entry.name} fill={entry.fill} />)}
            </Pie>
          </PieChart>
        </ChartContainer>
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center"><span className="text-2xl font-semibold tabular-nums">{current}%</span><span className="text-[9px] text-muted-foreground">当前风险</span></div>
      </div>
      <div className="flex flex-col gap-3">
        <div><div className="text-[10px] text-muted-foreground">如果不采取这项措施</div><div className="mt-0.5 text-lg font-semibold tabular-nums">{baseline}%</div></div>
        <div><div className="text-[10px] text-muted-foreground">预计少多少风险</div><div className="mt-0.5 text-lg font-semibold tabular-nums text-primary">-{reduction} 个百分点</div></div>
        <Badge variant="secondary">相对下降约 {relativeReduction}%</Badge>
      </div>
    </div>
  );
}

function TargetProgress({ state }: { state: { hba1c: number; egfr: number; uacr: number } }) {
  const rows: Array<{ key: MetricKey; value: string; score: number }> = [
    { key: "hba1c", value: `${state.hba1c}%`, score: clamp(100 - Math.max(0, state.hba1c - 7) * 30, 0, 100) },
    { key: "egfr", value: `${state.egfr}`, score: clamp((state.egfr / 60) * 100, 0, 100) },
    { key: "uacr", value: `${state.uacr}`, score: clamp((30 / Math.max(30, state.uacr)) * 100, 0, 100) },
  ];
  return (
    <div className="flex h-56 flex-col justify-center gap-5">
      {rows.map((row) => {
        const info = PLAIN_LANGUAGE_METRICS[row.key];
        return (
          <div key={row.key}>
            <div className="mb-1.5 flex items-end justify-between gap-3"><div><div className="text-xs font-semibold">{info.name} <span className="font-normal text-muted-foreground">({METRICS[row.key].label})</span></div><div className="text-[9px] text-muted-foreground">{info.goal}</div></div><span className="text-sm font-semibold tabular-nums">{row.value}</span></div>
            <Progress value={row.score} aria-label={`${info.name}目标接近度`} />
          </div>
        );
      })}
    </div>
  );
}

function PlainLanguageGuide({ confidence, evidenceCount }: { confidence: number; evidenceCount: number }) {
  const glossary = (Object.keys(PLAIN_LANGUAGE_METRICS) as MetricKey[]).map((key) => ({ key, ...PLAIN_LANGUAGE_METRICS[key] }));
  return (
    <Panel title="一分钟看懂医疗世界模型" icon={BookOpenText} meta="面向非医学专业人员">
      <div className="grid grid-cols-[1.2fr_1fr] gap-6">
        <div>
          <div className="grid grid-cols-4">
            {[
              { icon: Database, title: "收集事实", text: "读取检查、诊断和随访记录" },
              { icon: UserRound, title: "建立数字替身", text: "把分散信息组合成患者当前状态" },
              { icon: GitCompareArrows, title: "尝试不同方案", text: "在电脑中模拟，不直接作用于患者" },
              { icon: ShieldCheck, title: "比较未来结果", text: "观察哪些方案可能降低风险" },
            ].map((item, index) => {
              const Icon = item.icon;
              return <div key={item.title} className="border-r px-3 last:border-r-0"><div className="flex items-center gap-2"><span className="flex size-7 items-center justify-center rounded-md border bg-background text-primary"><Icon className="size-3.5" /></span><span className="text-xs font-semibold">{index + 1}. {item.title}</span></div><p className="mt-2 text-[10px] leading-4 text-muted-foreground">{item.text}</p></div>;
            })}
          </div>
          <div className="mt-4 flex items-center justify-between border-t pt-3 text-[10px] text-muted-foreground"><span>当前依据：{evidenceCount} 条临床证据</span><span>模型把握度：{confidence}%</span><span>研究模拟结果，不替代医生诊断和治疗决策</span></div>
        </div>
        <div className="border-l pl-5">
          <div className="mb-3 text-xs font-semibold">图表里的医学词是什么意思？</div>
          <div className="grid grid-cols-3 gap-4">
            {glossary.map((item) => <div key={item.key}><Badge variant="outline">{METRICS[item.key].label}</Badge><div className="mt-2 text-[11px] font-semibold">{item.name}</div><p className="mt-1 text-[9px] leading-4 text-muted-foreground">{item.meaning}</p></div>)}
          </div>
        </div>
      </div>
    </Panel>
  );
}

function ForecastMetric({ label, value, previous, delta, unit, emphasis = false }: { label: string; value: string | number; previous: string | number; delta?: number; unit: string; emphasis?: boolean }) {
  const change = delta === undefined ? 0 : Number(delta.toFixed(1));
  return <div className="border-r px-4 py-3 last:border-r-0"><div className="text-[11px] text-muted-foreground">{label}</div><div className={cn("mt-1 text-xl font-semibold tabular-nums", emphasis && "text-destructive")}>{value}</div><div className="mt-1 flex items-center gap-1.5 text-[10px] text-muted-foreground"><span>{previous}</span>{change !== 0 && <Badge variant={change < 0 ? "secondary" : "outline"}>{change > 0 ? "+" : ""}{change}</Badge>}<span>{unit}</span></div></div>;
}

function Panel({ title, icon: Icon, meta, action, children }: { title: string; icon: typeof Orbit; meta?: string; action?: React.ReactNode; children: React.ReactNode }) {
  return <section className="overflow-hidden rounded-md border bg-card"><div className="flex min-h-10 items-center justify-between border-b px-3 py-1.5"><div className="flex items-center gap-2"><Icon className="size-4 text-muted-foreground" /><h2 className="text-sm font-semibold">{title}</h2>{meta && <span className="text-[11px] text-muted-foreground">{meta}</span>}</div>{action}</div><div className="p-3">{children}</div></section>;
}

function MiniMetric({ label, value, emphasis = false }: { label: string; value: string; emphasis?: boolean }) {
  return <div className="border-r px-3 py-2 last:border-r-0"><div className="text-[10px] text-muted-foreground">{label}</div><div className={cn("mt-0.5 text-xs font-semibold tabular-nums", emphasis && "text-primary")}>{value}</div></div>;
}

function StateTransition({ status, time, title, detail, revealed = true }: { status: "observed" | "action" | "predicted" | "outcome"; time: string; title: string; detail: string; revealed?: boolean }) {
  const icons = { observed: Stethoscope, action: Sparkles, predicted: BrainCircuit, outcome: CheckCircle2 };
  const Icon = icons[status];
  return <motion.div className="grid grid-cols-[42px_30px_minmax(0,1fr)] items-start gap-2" animate={{ opacity: revealed ? 1 : 0.28, x: revealed ? 0 : 5 }}><div className="pt-1 font-mono text-[10px] text-muted-foreground">{time}</div><div className={cn("flex size-7 items-center justify-center rounded-md border bg-background", status === "action" && revealed && "border-primary text-primary", status === "outcome" && revealed && "bg-primary text-primary-foreground")}><Icon className="size-3.5" /></div><div className="min-w-0 border-b pb-2 last:border-b-0"><div className="truncate text-xs font-semibold">{revealed ? title : "等待状态生成"}</div><p className="mt-0.5 text-[10px] leading-4 text-muted-foreground">{revealed ? detail : "模型正在推进统一时间轴"}</p></div></motion.div>;
}

function ScenarioTable({ rows, active, onSelect }: { rows: Simulation["scenarios"]; active: Intervention; onSelect: (value: Intervention) => void }) {
  return <Table><TableHeader><TableRow className="bg-muted/35 hover:bg-muted/35"><TableHead>方案</TableHead><TableHead>预计 HbA1c</TableHead><TableHead>预计 eGFR</TableHead><TableHead>恶化风险</TableHead><TableHead>风险下降</TableHead><TableHead>响应概率</TableHead><TableHead>综合收益</TableHead><TableHead className="w-12"><span className="sr-only">选择</span></TableHead></TableRow></TableHeader><TableBody>{rows.map((row, index) => <TableRow key={row.key} className={cn("cursor-pointer", row.key === active && "bg-muted/50")} onClick={() => onSelect(row.key)}><TableCell><div className="flex items-center gap-2"><span className="flex size-5 items-center justify-center rounded-sm bg-muted text-[10px] font-semibold">{index + 1}</span><div><div className="text-xs font-semibold">{INTERVENTIONS[row.key].label}</div><div className="text-[10px] text-muted-foreground">{INTERVENTIONS[row.key].description}</div></div>{row.key === active && <Badge variant="outline">当前</Badge>}</div></TableCell><TableCell className="tabular-nums">{row.hba1c}%</TableCell><TableCell className="tabular-nums">{row.egfr}</TableCell><TableCell><Badge variant={row.risk >= 40 ? "destructive" : "secondary"}>{row.risk}%</Badge></TableCell><TableCell className="font-semibold tabular-nums text-primary">-{row.reduction} pp</TableCell><TableCell className="tabular-nums">{row.response}%</TableCell><TableCell><div className="flex items-center gap-2"><div className="h-1.5 w-20 overflow-hidden rounded-full bg-muted"><div className="h-full bg-primary" style={{ width: `${row.benefit}%` }} /></div><span className="text-xs tabular-nums">{row.benefit}</span></div></TableCell><TableCell><ChevronRight className="size-4 text-muted-foreground" /></TableCell></TableRow>)}</TableBody></Table>;
}

function RiskBadge({ level }: { level: SemanticPatient["risk_level"] }) {
  return <Badge variant={level === "high" ? "destructive" : level === "medium" ? "secondary" : "outline"}>{riskLabel(level)}</Badge>;
}

function WorldModelSkeleton() {
  return <div className="flex flex-col gap-4"><Skeleton className="h-24" /><div className="grid grid-cols-[1.55fr_0.65fr] gap-4"><Skeleton className="h-80" /><Skeleton className="h-80" /></div><div className="grid grid-cols-3 gap-4"><Skeleton className="h-64" /><Skeleton className="h-64" /><Skeleton className="h-64" /></div></div>;
}

type Simulation = ReturnType<typeof simulate>;

function simulate(profile: SemanticPatientProfile, horizon: Horizon, intervention: Intervention, adherence: number) {
  const hba1c = factNumber(profile.facts, "LAB_HBA1C", 7.8);
  const egfr = factNumber(profile.facts, "LAB_EGFR", 72);
  const uacr = factNumber(profile.facts, "LAB_UACR", 24);
  const initial = { hba1c, egfr, uacr };
  const riskBase = clamp(Math.round(14 + Math.max(0, hba1c - 6.5) * 9 + Math.max(0, 65 - egfr) * 0.45 + Math.max(0, uacr - 20) * 0.11), 12, 78);
  const adherenceFactor = adherence / 100;
  const effects: Record<Intervention, { glucose: number; renal: number; albumin: number; risk: number }> = {
    standard: { glucose: 0.22, renal: 0.08, albumin: 0.08, risk: 0.06 },
    intensive: { glucose: 1.32, renal: 0.20, albumin: 0.16, risk: 0.30 },
    renal: { glucose: 0.48, renal: 0.82, albumin: 0.42, risk: 0.27 },
    lifestyle: { glucose: 0.78, renal: 0.25, albumin: 0.18, risk: 0.18 },
  };
  const months = horizon / 30;
  const selected = effects[intervention];
  const steps = horizon === 30 ? 6 : horizon === 90 ? 9 : 12;
  const trajectory = Array.from({ length: steps + 1 }, (_, index) => {
    const progress = index / steps;
    const day = Math.round(horizon * progress);
    const naturalHba1c = hba1c + months * 0.10 * progress;
    const naturalEgfr = egfr - months * (egfr < 60 ? 1.2 : 0.65) * progress;
    const naturalUacr = uacr * (1 + months * 0.055 * progress);
    const responseCurve = 1 - Math.exp(-3 * progress);
    return {
      day,
      label: day === 0 ? "当前" : `+${day}d`,
      hba1cBaseline: round(naturalHba1c, 1),
      hba1cIntervention: round(naturalHba1c - selected.glucose * adherenceFactor * responseCurve, 1),
      egfrBaseline: round(naturalEgfr, 0),
      egfrIntervention: round(naturalEgfr + selected.renal * months * adherenceFactor * responseCurve, 0),
      uacrBaseline: round(naturalUacr, 0),
      uacrIntervention: round(naturalUacr * (1 - selected.albumin * adherenceFactor * responseCurve), 0),
    };
  });
  const finalPoint = trajectory.at(-1)!;
  const baselineFinal = { hba1c: finalPoint.hba1cBaseline, egfr: finalPoint.egfrBaseline, uacr: finalPoint.uacrBaseline };
  const final = { hba1c: finalPoint.hba1cIntervention, egfr: finalPoint.egfrIntervention, uacr: finalPoint.uacrIntervention };
  const baselineRisk = clamp(Math.round(riskBase + months * 2.2), 10, 88);
  const interventionRisk = clamp(Math.round(baselineRisk * (1 - selected.risk * adherenceFactor)), 7, 84);
  const riskReduction = baselineRisk - interventionRisk;
  const riskTimeline = trajectory.map((point, index) => ({ label: point.label, baseline: Math.round(riskBase + (baselineRisk - riskBase) * index / steps), intervention: Math.round(riskBase + (interventionRisk - riskBase) * index / steps) }));
  const radarBase = [
    clamp(Math.round(hba1c * 9), 10, 95),
    clamp(Math.round((110 - egfr) * 1.1), 8, 95),
    clamp(Math.round(uacr * 0.72), 8, 95),
    profile.patient.risk_level === "high" ? 76 : profile.patient.risk_level === "medium" ? 48 : 24,
    profile.summary.abnormal_count * 10,
  ];
  const radar = ["血糖失控", "肾功能", "白蛋白尿", "并发症", "诊疗缺口"].map((risk, index) => ({ risk, baseline: radarBase[index], intervention: clamp(Math.round(radarBase[index] * (1 - selected.risk * adherenceFactor * (index === 4 ? 0.5 : 1))), 5, 95) }));
  const drivers = [
    { name: `HbA1c ${hba1c}%`, contribution: clamp(Math.round((hba1c - 5.8) * 12), 4, 42) },
    { name: `eGFR ${egfr}`, contribution: clamp(Math.round((80 - egfr) * 0.8), 3, 38) },
    { name: `UACR ${uacr}`, contribution: clamp(Math.round(uacr * 0.24), 3, 36) },
    { name: "诊疗缺口", contribution: profile.facts.some((fact) => fact.status === "missing") ? 18 : 4 },
    { name: "年龄负荷", contribution: clamp(Math.round((ageOf(profile.patient.birth_date) - 35) * 0.38), 4, 25) },
  ].sort((a, b) => b.contribution - a.contribution);
  const scenarios = (Object.keys(INTERVENTIONS) as Intervention[]).map((key) => {
    const effect = effects[key];
    const risk = clamp(Math.round(baselineRisk * (1 - effect.risk * adherenceFactor)), 7, 84);
    return {
      key,
      hba1c: round(hba1c + months * 0.1 - effect.glucose * adherenceFactor, 1),
      egfr: round(egfr - months * (egfr < 60 ? 1.2 : 0.65) + effect.renal * months * adherenceFactor, 0),
      risk,
      reduction: baselineRisk - risk,
      response: clamp(Math.round(48 + effect.risk * 110 * adherenceFactor), 50, 91),
      benefit: clamp(Math.round(46 + effect.risk * 120 + effect.glucose * 12 + effect.renal * 8), 48, 96),
    };
  }).sort((a, b) => b.benefit - a.benefit);
  const confidence = clamp(Math.round(78 + profile.patient.completeness * 0.16), 80, 95);
  const evidenceCount = profile.facts.reduce((sum, fact) => sum + fact.evidences.length, 0);
  const responseProbability = scenarios.find((row) => row.key === intervention)?.response ?? 70;
  return {
    initial,
    final,
    baselineFinal,
    trajectory,
    baselineRisk,
    interventionRisk,
    riskReduction,
    riskTimeline,
    radar,
    drivers,
    scenarios,
    confidence,
    coverage: profile.patient.completeness,
    evidenceCount,
    responseProbability,
    midState: final.hba1c < hba1c - 0.3 ? "出现治疗响应" : "状态趋于稳定",
    futureState: interventionRisk < 30 ? "进入低风险稳定态" : interventionRisk < 50 ? "风险下降，继续监测" : "仍处高风险状态",
  };
}

function factNumber(facts: SemanticFact[], code: string, fallback: number) {
  const value = Number(facts.find((fact) => fact.concept_code === code)?.value);
  return Number.isFinite(value) ? value : fallback;
}

function metricDomain(metric: MetricKey, data: Array<Record<string, string | number>>) {
  const values = data.flatMap((row) => [Number(row[`${metric}Baseline`]), Number(row[`${metric}Intervention`])]);
  const min = Math.min(...values, METRICS[metric].target);
  const max = Math.max(...values, METRICS[metric].target);
  const pad = metric === "hba1c" ? 0.5 : Math.max(4, (max - min) * 0.25);
  return [Math.max(0, Math.floor((min - pad) * 10) / 10), Math.ceil((max + pad) * 10) / 10];
}

function buildBodySystemData(simulation: Simulation, progress: number) {
  const before = {
    glucose: clamp(Math.round(100 - Math.max(0, simulation.initial.hba1c - 5.8) * 18), 18, 92),
    renal: clamp(Math.round(simulation.initial.egfr), 18, 96),
    albumin: clamp(Math.round(100 - simulation.initial.uacr * 0.9), 18, 96),
    overall: clamp(100 - simulation.baselineRisk, 12, 92),
  };
  const after = {
    glucose: clamp(Math.round(100 - Math.max(0, simulation.final.hba1c - 5.8) * 18), 18, 96),
    renal: clamp(Math.round(simulation.final.egfr), 18, 96),
    albumin: clamp(Math.round(100 - simulation.final.uacr * 0.9), 18, 96),
    overall: clamp(100 - simulation.interventionRisk, 12, 96),
  };
  return [
    { system: "血糖", before: before.glucose, after: Math.round(lerp(before.glucose, after.glucose, progress)) },
    { system: "肾功能", before: before.renal, after: Math.round(lerp(before.renal, after.renal, progress)) },
    { system: "肾损伤", before: before.albumin, after: Math.round(lerp(before.albumin, after.albumin, progress)) },
    { system: "总体", before: before.overall, after: Math.round(lerp(before.overall, after.overall, progress)) },
  ];
}

function stateTitle(initial: { hba1c: number; egfr: number; uacr: number }) {
  if (initial.hba1c >= 8 || initial.egfr < 60 || initial.uacr >= 30) return "多指标高风险状态";
  if (initial.hba1c >= 7) return "血糖未达标状态";
  return "专病稳定管理状态";
}

function round(value: number, decimals: number) {
  const factor = 10 ** decimals;
  return Math.round(value * factor) / factor;
}

function lerp(start: number, end: number, progress: number) {
  return start + (end - start) * clamp(progress, 0, 1);
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function riskRank(level: SemanticPatient["risk_level"]) {
  return { high: 0, medium: 1, low: 2 }[level];
}

function riskLabel(level: SemanticPatient["risk_level"]) {
  return { high: "高风险", medium: "中风险", low: "低风险" }[level];
}

function ageOf(birthDate: string) {
  const birth = new Date(birthDate);
  const today = new Date();
  let age = today.getFullYear() - birth.getFullYear();
  if (today.getMonth() < birth.getMonth() || (today.getMonth() === birth.getMonth() && today.getDate() < birth.getDate())) age -= 1;
  return age;
}

function errorMessage(reason: unknown, fallback: string) {
  return reason instanceof Error ? reason.message : fallback;
}
