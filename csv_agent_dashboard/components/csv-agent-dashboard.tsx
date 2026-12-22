"use client";

import { startTransition, useEffect, useMemo, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Activity,
  Database,
  RefreshCcw,
  SendHorizonal,
  Sparkles,
  Table2,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ComposedChart,
  LabelList,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { cn } from "@/lib/utils";

type TableData = {
  columns: string[];
  rows: string[][];
};

type ChartData = {
  type: "bar" | "pie" | "scatter" | "line" | "area" | "composed";
  x?: string;
  y?: string;
  y2?: string;
  group_by?: string;
  data: Record<string, string | number>[];
  title?: string;
  subtitle?: string;
  series?: {
    column: string;
    label?: string;
    axis?: "left" | "right";
    chart_type?: "bar" | "line" | "area" | "scatter" | "pie";
    color?: string | null;
    stack_id?: string | null;
  }[];
  options?: {
    orientation?: "vertical" | "horizontal";
    stacked?: boolean;
    show_labels?: boolean;
    show_legend?: boolean;
    show_tooltip?: boolean;
    donut?: boolean;
    x_axis?: {
      column?: string;
      label?: string;
      data_type?: "category" | "number" | "datetime";
    };
  };
};

type ChartSeries = NonNullable<ChartData["series"]>[number];

type AssistantPayload = {
  summary?: string | null;
  table?: TableData | null;
  chart?: ChartData | null;
  insight?: string | null;
};

type Message =
  | {
      id: string;
      role: "user";
      text: string;
    }
  | {
      id: string;
      role: "assistant";
      payload: AssistantPayload;
    };

const API_URL =
  process.env.NEXT_PUBLIC_CSV_AGENT_API_URL ?? "http://127.0.0.1:8000";

const starterPrompts = [
  "Which supplier has the highest unit cost in the suppliers data?",
  "Show defects by production line from the factory logs.",
  "Give me the top 5 rows from production logs with the largest output.",
];

const initialMessage: Message = {
  id: "initial-assistant",
  role: "assistant",
  payload: {
    summary:
      "Ask a question about your CSV data and you’ll get a concise answer, the supporting rows, and a chart when the result is visualizable.",
    insight:
      "Good prompts include top-N rankings, category comparisons, outlier checks, and time-based trends.",
  },
};

function renderChart(chart: ChartData) {
  const { type, x, y, data, y2, series = [], options } = chart;

  const axisName = (value: string) => value.replaceAll("_", " ");
  const palette = ["#4dd0b3", "#f8b84e", "#7aa2ff", "#ff8a5b", "#9f7aea"];
  const resolvedSeries: ChartSeries[] =
    series.length > 0
      ? series
      : y
        ? [
            {
              column: y,
              label: axisName(y),
              axis: "left",
              chart_type: type === "composed" ? "bar" : type,
              color: null,
              stack_id: null,
            },
          ]
        : [];
  const showLabels = options?.show_labels ?? false;
  const showLegend = options?.show_legend ?? resolvedSeries.length > 1;
  const showTooltip = options?.show_tooltip ?? true;
  const layout = options?.orientation === "horizontal" ? "vertical" : "horizontal";
  const xKey = x ?? options?.x_axis?.column ?? "x";
  const primarySeries = resolvedSeries[0];

  const groupedSeriesChart =
    (type === "line" || type === "area") &&
    resolvedSeries.length === 1 &&
    chart.group_by &&
    data.some((row) => row[chart.group_by!] !== undefined);

  const pivotedChart = groupedSeriesChart
    ? (() => {
        const groupKey = chart.group_by as string;
        const valueKey = primarySeries?.column;
        if (!valueKey) {
          return null;
        }

        const groupValues = Array.from(
          new Set(
            data
              .map((row) => row[groupKey])
              .filter((value): value is string | number => value !== undefined),
          ),
        );

        if (groupValues.length <= 1) {
          return null;
        }

        const rowsByX = new Map<string, Record<string, string | number>>();
        for (const row of data) {
          const xValue = row[xKey];
          if (xValue === undefined) {
            continue;
          }
          const rowKey = String(xValue);
          const existing = rowsByX.get(rowKey) ?? { [xKey]: xValue };
          const groupValue = row[groupKey];
          if (groupValue !== undefined) {
            existing[String(groupValue)] = row[valueKey];
          }
          rowsByX.set(rowKey, existing);
        }

        const pivotSeries: ChartSeries[] = groupValues.map((groupValue, index) => ({
          column: String(groupValue),
          label: String(groupValue),
          axis: primarySeries.axis,
          chart_type: primarySeries.chart_type,
          color: palette[index % palette.length],
          stack_id: null,
        }));

        return {
          data: Array.from(rowsByX.values()),
          series: pivotSeries,
        };
      })()
    : null;

  const effectiveData = pivotedChart?.data ?? data;
  const effectiveSeries = pivotedChart?.series ?? resolvedSeries;
  const effectiveShowLegend = showLegend || effectiveSeries.length > 1;

  if (!effectiveData.length) {
    return null;
  }

  const common = (
    <>
      <CartesianGrid stroke="rgba(163, 194, 255, 0.12)" vertical={false} />
      <XAxis
        dataKey={xKey}
        type={layout === "vertical" ? "number" : "category"}
        stroke="#8ca4c8"
        tickLine={false}
        axisLine={false}
        name={chart.options?.x_axis?.label ?? (xKey ? axisName(xKey) : undefined)}
      />
      <YAxis
        yAxisId="left"
        type={layout === "vertical" ? "category" : "number"}
        stroke="#8ca4c8"
        tickLine={false}
        axisLine={false}
      />
      {effectiveSeries.some((item) => item.axis === "right") ? (
        <YAxis
          yAxisId="right"
          orientation="right"
          stroke="#f8b84e"
          tickLine={false}
          axisLine={false}
        />
      ) : null}
      {showTooltip ? (
        <Tooltip
          contentStyle={{
            background: "#08111d",
            border: "1px solid rgba(163, 194, 255, 0.18)",
            borderRadius: 16,
          }}
        />
      ) : null}
      {effectiveShowLegend ? <Legend /> : null}
    </>
  );

  if (type === "bar" && effectiveSeries.length <= 1 && !y2) {
    return (
      <ResponsiveContainer width="100%" height={280}>
        <BarChart data={effectiveData} layout={layout}>
          {common}
          <Bar
            dataKey={effectiveSeries[0]?.column}
            fill={effectiveSeries[0]?.color ?? palette[0]}
            radius={[10, 10, 0, 0]}
          >
            {showLabels ? <LabelList dataKey={effectiveSeries[0]?.column} position="top" /> : null}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    );
  }

  if (type === "line" && effectiveSeries.length <= 1 && !y2) {
    return (
      <ResponsiveContainer width="100%" height={280}>
        <LineChart data={effectiveData}>
          {common}
          <Line
            type="monotone"
            dataKey={effectiveSeries[0]?.column}
            stroke={effectiveSeries[0]?.color ?? "#f8b84e"}
            strokeWidth={3}
            dot={{ fill: effectiveSeries[0]?.color ?? "#f8b84e", r: 4 }}
            label={showLabels}
          />
        </LineChart>
      </ResponsiveContainer>
    );
  }

  if (type === "area" && effectiveSeries.length <= 1 && !y2) {
    return (
      <ResponsiveContainer width="100%" height={280}>
        <AreaChart data={effectiveData}>
          {common}
          <Area
            type="monotone"
            dataKey={effectiveSeries[0]?.column}
            stroke={effectiveSeries[0]?.color ?? palette[0]}
            fill={effectiveSeries[0]?.color ?? palette[0]}
            fillOpacity={0.24}
          >
            {showLabels ? <LabelList dataKey={effectiveSeries[0]?.column} position="top" /> : null}
          </Area>
        </AreaChart>
      </ResponsiveContainer>
    );
  }

  if (type === "composed" || effectiveSeries.length > 1 || y2) {
    return (
      <ResponsiveContainer width="100%" height={300}>
        <ComposedChart data={effectiveData} layout={layout}>
          {common}
          {effectiveSeries.map((item, index) => {
            const color = item.color ?? palette[index % palette.length];
            const chartType = item.chart_type ?? (index === 0 ? "bar" : "line");
            const yAxisId = item.axis === "right" ? "right" : "left";

            if (chartType === "line") {
              return (
                <Line
                  key={`${item.column}-${index}`}
                  yAxisId={yAxisId}
                  type="monotone"
                  dataKey={item.column}
                  name={item.label ?? axisName(item.column)}
                  stroke={color}
                  strokeWidth={3}
                  dot={{ fill: color, r: 4 }}
                  label={showLabels}
                />
              );
            }

            if (chartType === "area") {
              return (
                <Area
                  key={`${item.column}-${index}`}
                  yAxisId={yAxisId}
                  type="monotone"
                  dataKey={item.column}
                  name={item.label ?? axisName(item.column)}
                  stroke={color}
                  fill={color}
                  fillOpacity={0.2}
                  stackId={options?.stacked ? item.stack_id ?? "stack" : item.stack_id ?? undefined}
                >
                  {showLabels ? <LabelList dataKey={item.column} position="top" /> : null}
                </Area>
              );
            }

            return (
              <Bar
                key={`${item.column}-${index}`}
                yAxisId={yAxisId}
                dataKey={item.column}
                name={item.label ?? axisName(item.column)}
                fill={color}
                radius={[10, 10, 0, 0]}
                stackId={options?.stacked ? item.stack_id ?? "stack" : item.stack_id ?? undefined}
              >
                {showLabels ? <LabelList dataKey={item.column} position="top" /> : null}
              </Bar>
            );
          })}
        </ComposedChart>
      </ResponsiveContainer>
    );
  }

  if (type === "scatter") {
    return (
      <ResponsiveContainer width="100%" height={280}>
        <ScatterChart>
          <CartesianGrid stroke="rgba(163, 194, 255, 0.12)" />
          <XAxis
            dataKey={xKey}
            name={axisName(xKey)}
            stroke="#8ca4c8"
            tickLine={false}
            axisLine={false}
          />
          <YAxis
            dataKey={effectiveSeries[0]?.column}
            name={axisName(effectiveSeries[0]?.column ?? "value")}
            stroke="#8ca4c8"
            tickLine={false}
            axisLine={false}
          />
          {showTooltip ? (
            <Tooltip
              cursor={{ strokeDasharray: "4 4" }}
              contentStyle={{
                background: "#08111d",
                border: "1px solid rgba(163, 194, 255, 0.18)",
                borderRadius: 16,
              }}
            />
          ) : null}
          <Scatter data={effectiveData} fill={effectiveSeries[0]?.color ?? "#7aa2ff"} />
        </ScatterChart>
      </ResponsiveContainer>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={280}>
      <PieChart>
        <Pie
          data={effectiveData}
          dataKey={effectiveSeries[0]?.column}
          nameKey={xKey}
          outerRadius={92}
          innerRadius={options?.donut ? 48 : 0}
          fill={effectiveSeries[0]?.color ?? "#4dd0b3"}
          stroke="rgba(7, 17, 31, 0.8)"
          label={showLabels}
        />
        {showTooltip ? (
          <Tooltip
            contentStyle={{
              background: "#08111d",
              border: "1px solid rgba(163, 194, 255, 0.18)",
              borderRadius: 16,
            }}
          />
        ) : null}
      </PieChart>
    </ResponsiveContainer>
  );
}

function ResultTable({ table }: { table: TableData }) {
  return (
    <div className="overflow-hidden rounded-[22px] border border-white/10">
      <div className="overflow-x-auto">
        <table className="min-w-full border-collapse text-left text-sm">
          <thead className="bg-white/5 text-[#9dd7ff]">
            <tr>
              {table.columns.map((column) => (
                <th key={column} className="px-4 py-3 font-medium">
                  {column}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row, rowIndex) => (
              <tr
                key={`${rowIndex}-${row.join("-")}`}
                className="border-t border-white/5 text-[#d7e5ff]"
              >
                {row.map((cell, cellIndex) => (
                  <td key={`${rowIndex}-${cellIndex}`} className="px-4 py-3">
                    {cell}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function AssistantBubble({ payload }: { payload: AssistantPayload }) {
  return (
    <div className="max-w-[min(860px,100%)] rounded-[28px] border border-white/10 bg-[rgba(8,23,41,0.9)] p-5 shadow-[0_24px_80px_rgba(0,0,0,0.25)]">
      {payload.summary ? (
        <div className="prose prose-invert prose-sm max-w-none text-[#ecf4ff]">
          <ReactMarkdown remarkPlugins={[remarkGfm]} disallowedElements={["img", "a"]} unwrapDisallowed>
            {payload.summary}
          </ReactMarkdown>
        </div>
      ) : null}

      {payload.insight ? (
        <div className="mt-4 rounded-[22px] border border-[#4dd0b3]/20 bg-[#4dd0b3]/10 p-4 text-sm text-[#c8fff4]">
          <div className="mb-1 flex items-center gap-2 text-xs uppercase tracking-[0.24em] text-[#7be2cd]">
            <Sparkles className="h-3.5 w-3.5" />
            Insight
          </div>
          <ReactMarkdown remarkPlugins={[remarkGfm]} disallowedElements={["img", "a"]} unwrapDisallowed>
            {payload.insight}
          </ReactMarkdown>
        </div>
      ) : null}

      {payload.chart ? (
        <div className="mt-4 rounded-[22px] border border-white/10 bg-black/10 p-4">
          <div className="mb-3 text-xs uppercase tracking-[0.24em] text-[#8ca4c8]">
            Chart Preview
          </div>
          {payload.chart.title ? (
            <div className="mb-3">
              <div className="text-sm font-medium text-[#ecf4ff]">
                {payload.chart.title}
              </div>
              {payload.chart.subtitle ? (
                <div className="mt-1 text-xs text-[#8ca4c8]">
                  {payload.chart.subtitle}
                </div>
              ) : null}
            </div>
          ) : null}
          {renderChart(payload.chart)}
        </div>
      ) : null}

      {payload.table ? (
        <div className="mt-4">
          <ResultTable table={payload.table} />
        </div>
      ) : null}
    </div>
  );
}

export function CsvAgentDashboard() {
  const [messages, setMessages] = useState<Message[]>([initialMessage]);
  const [accessToken, setAccessToken] = useState("");
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [backendStatus, setBackendStatus] = useState<"checking" | "ready" | "offline">("checking");
  const viewportRef = useRef<HTMLDivElement>(null);

  const latestAssistant = useMemo(() => {
    return [...messages].reverse().find((message) => message.role === "assistant");
  }, [messages]);

  useEffect(() => {
    async function checkHealth() {
      try {
        const response = await fetch(`${API_URL}/health`);
        if (!response.ok) {
          throw new Error("health check failed");
        }
        setBackendStatus("ready");
      } catch {
        setBackendStatus("offline");
      }
    }

    checkHealth();
  }, []);

  useEffect(() => {
    const element = viewportRef.current;
    if (!element) {
      return;
    }

    element.scrollTo({
      top: element.scrollHeight,
      behavior: "smooth",
    });
  }, [messages, loading]);

  async function sendMessage(prompt?: string) {
    const text = (prompt ?? input).trim();
    if (!text || loading) {
      return;
    }
    const token = accessToken.trim();
    if (!token) {
      setError("Enter the CSV agent access token.");
      return;
    }

    setError(null);
    setLoading(true);
    setInput("");

    startTransition(() => {
      setMessages((current) => [
        ...current,
        { id: crypto.randomUUID(), role: "user", text },
      ]);
    });

    try {
      const response = await fetch(`${API_URL}/query`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ question: text }),
      });

      if (!response.ok) {
        const messagesByStatus: Record<number, string> = {
          401: "Check your CSV agent access token.",
          413: "The question is too large.",
          422: "Enter a question between 1 and 4,000 characters.",
          429: "The CSV agent has reached a query limit. Try again later.",
          503: "Set the access token on the CSV backend, then restart it.",
        };
        throw new Error(messagesByStatus[response.status] ?? "The CSV backend could not complete the query.");
      }

      const payload = (await response.json()) as AssistantPayload;
      startTransition(() => {
        setMessages((current) => [
          ...current,
          { id: crypto.randomUUID(), role: "assistant", payload },
        ]);
      });
    } catch (requestError) {
      const message =
        requestError instanceof Error
          ? requestError.message
          : "Unable to reach the backend.";
      setError(message);
    } finally {
      setLoading(false);
    }
  }

  const tableRowCount =
    latestAssistant && latestAssistant.role === "assistant" && latestAssistant.payload.table
      ? latestAssistant.payload.table.rows.length
      : 0;

  const chartType =
    latestAssistant && latestAssistant.role === "assistant" && latestAssistant.payload.chart
      ? latestAssistant.payload.chart.type
      : "none";

  return (
    <main className="min-h-screen px-4 py-4 text-white md:px-6">
      <div className="mx-auto grid min-h-[calc(100vh-2rem)] max-w-[1600px] gap-4 lg:grid-cols-[280px_minmax(0,1fr)_320px]">
        <aside className="rounded-[30px] border border-white/10 bg-[var(--bg-soft)] p-5 backdrop-blur-xl">
          <div className="rounded-[24px] border border-[#4dd0b3]/20 bg-[#4dd0b3]/10 p-4">
            <div className="mono text-xs uppercase tracking-[0.28em] text-[#8df0da]">
              CSV Agent
            </div>
            <h1 className="mt-3 text-3xl font-semibold leading-tight">
              Query your tables like a control room.
            </h1>
            <p className="mt-3 text-sm leading-6 text-[#b3c7e8]">
              Explore operational data in plain language. Ask for summaries, rankings,
              comparisons, or trends across the available CSV datasets.
            </p>
          </div>

          <div className="mt-5 space-y-3">
            <div className="rounded-[24px] border border-white/10 bg-[var(--panel)] p-4">
              <div className="flex items-center gap-2 text-sm text-[#d9e8ff]">
                <Database className="h-4 w-4 text-[#7aa2ff]" />
                Backend
              </div>
              <div className="mt-3 flex items-center gap-2 text-sm">
                <span
                  className={cn(
                    "h-2.5 w-2.5 rounded-full",
                    backendStatus === "ready" && "bg-[#4dd0b3]",
                    backendStatus === "checking" && "bg-[#f8b84e]",
                    backendStatus === "offline" && "bg-[#ff8f8f]",
                  )}
                />
                <span className="text-[#b3c7e8]">
                  {backendStatus === "ready" && "Connected"}
                  {backendStatus === "checking" && "Checking"}
                  {backendStatus === "offline" && "Offline"}
                </span>
              </div>
              <div className="mono mt-3 text-xs text-[#8ca4c8]">{API_URL}</div>
              <label className="mt-4 block text-sm text-[#d9e8ff]">
                Access token
                <input
                  type="password"
                  autoComplete="off"
                  spellCheck={false}
                  value={accessToken}
                  onChange={(event) => setAccessToken(event.target.value)}
                  className="mt-2 w-full rounded-lg border border-white/10 bg-white/5 px-3 py-2 text-sm text-white"
                />
              </label>
            </div>

            <div className="rounded-[24px] border border-white/10 bg-[var(--panel)] p-4">
              <div className="flex items-center gap-2 text-sm text-[#d9e8ff]">
                <RefreshCcw className="h-4 w-4 text-[#f8b84e]" />
                Starter Prompts
              </div>
              <div className="mt-3 space-y-2">
                {starterPrompts.map((prompt) => (
                  <button
                    key={prompt}
                    onClick={() => sendMessage(prompt)}
                    className="w-full rounded-2xl border border-white/10 bg-white/5 px-3 py-3 text-left text-sm text-[#c8d8f5] transition hover:border-[#7aa2ff]/30 hover:bg-white/10"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </aside>

        <section className="flex min-h-[70vh] flex-col overflow-hidden rounded-[30px] border border-white/10 bg-[var(--bg-soft)] backdrop-blur-xl">
          <div className="border-b border-white/10 px-5 py-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <div className="mono text-xs uppercase tracking-[0.28em] text-[#8ca4c8]">
                  Conversation Workspace
                </div>
                <div className="mt-1 text-sm text-[#c3d4f3]">
                  Each reply can include a written answer, a result table, and a visualization.
                </div>
              </div>
              <div className="rounded-full border border-white/10 bg-white/5 px-3 py-1 text-xs text-[#b3c7e8]">
                Enter to send, Shift+Enter for newline
              </div>
            </div>
          </div>

          <div ref={viewportRef} className="flex-1 overflow-y-auto px-5 py-5">
            <div className="space-y-4">
              {messages.map((message) => (
                <div
                  key={message.id}
                  className={cn(
                    "flex",
                    message.role === "user" ? "justify-end" : "justify-start",
                  )}
                >
                  {message.role === "user" ? (
                    <div className="max-w-[min(720px,100%)] rounded-[28px] bg-[linear-gradient(135deg,#7aa2ff_0%,#4dd0b3_100%)] px-5 py-4 text-[#07111f] shadow-[0_16px_50px_rgba(77,208,179,0.15)]">
                      {message.text}
                    </div>
                  ) : (
                    <AssistantBubble payload={message.payload} />
                  )}
                </div>
              ))}

              {loading ? (
                <div className="flex justify-start">
                  <div className="rounded-[24px] border border-white/10 bg-[var(--panel)] px-5 py-4 text-sm text-[#b3c7e8]">
                    Analyzing the data and preparing your results...
                  </div>
                </div>
              ) : null}
            </div>
          </div>

          <div className="border-t border-white/10 p-5">
            <div className="rounded-[28px] border border-white/10 bg-[var(--panel-strong)] p-3 shadow-[0_24px_80px_rgba(0,0,0,0.25)]">
              <textarea
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    void sendMessage();
                  }
                }}
                placeholder="Ask about suppliers, production logs, defects, or any available CSV table..."
                maxLength={4000}
                rows={3}
                className="min-h-24 w-full resize-none border-0 bg-transparent px-2 py-2 text-sm leading-6 text-white outline-none placeholder:text-[#6f87ab]"
              />
              <div className="mt-3 flex items-center justify-between gap-3">
                <div aria-live="polite" className="mono text-xs text-[#6f87ab]">
                  {error ? `Last error: ${error}` : "Ready to answer questions about your CSV datasets"}
                </div>
                <button
                  onClick={() => sendMessage()}
                  disabled={loading || !input.trim()}
                  className={cn(
                    "inline-flex items-center gap-2 rounded-full px-4 py-2 text-sm font-medium transition",
                    loading || !input.trim()
                      ? "cursor-not-allowed bg-white/10 text-[#6f87ab]"
                      : "bg-[#4dd0b3] text-[#07111f] hover:bg-[#69ddc3]",
                  )}
                >
                  <SendHorizonal className="h-4 w-4" />
                  Send
                </button>
              </div>
            </div>
          </div>
        </section>

        <aside className="rounded-[30px] border border-white/10 bg-[var(--bg-soft)] p-5 backdrop-blur-xl">
          <div className="mono text-xs uppercase tracking-[0.28em] text-[#8ca4c8]">
            Session Readout
          </div>

          <div className="mt-4 grid gap-3">
            <div className="rounded-[24px] border border-white/10 bg-[var(--panel)] p-4">
              <div className="flex items-center gap-2 text-sm text-[#d9e8ff]">
                <Activity className="h-4 w-4 text-[#4dd0b3]" />
                Messages
              </div>
              <div className="mt-3 text-3xl font-semibold">{messages.length}</div>
              <div className="mt-1 text-sm text-[#8ca4c8]">Total turns in this workspace</div>
            </div>

            <div className="rounded-[24px] border border-white/10 bg-[var(--panel)] p-4">
              <div className="flex items-center gap-2 text-sm text-[#d9e8ff]">
                <Table2 className="h-4 w-4 text-[#7aa2ff]" />
                Latest Table
              </div>
              <div className="mt-3 text-3xl font-semibold">{tableRowCount}</div>
              <div className="mt-1 text-sm text-[#8ca4c8]">Rows in the last result payload</div>
            </div>

            <div className="rounded-[24px] border border-white/10 bg-[var(--panel)] p-4">
              <div className="flex items-center gap-2 text-sm text-[#d9e8ff]">
                <Sparkles className="h-4 w-4 text-[#f8b84e]" />
                Latest Chart
              </div>
              <div className="mt-3 text-2xl font-semibold capitalize">{chartType}</div>
              <div className="mt-1 text-sm text-[#8ca4c8]">Visualization selected by the agent</div>
            </div>

            <div className="rounded-[24px] border border-white/10 bg-[linear-gradient(180deg,rgba(122,162,255,0.16),rgba(77,208,179,0.08))] p-4">
              <div className="mono text-xs uppercase tracking-[0.28em] text-[#b5d8ff]">
                What To Ask
              </div>
              <p className="mt-3 text-sm leading-6 text-[#dceaff]">
                Try questions like &ldquo;Which supplier has the highest cost?&rdquo;,
                &ldquo;Show monthly output trends&rdquo;, or &ldquo;Compare defects by production line&rdquo;.
              </p>
            </div>
          </div>
        </aside>
      </div>
    </main>
  );
}
