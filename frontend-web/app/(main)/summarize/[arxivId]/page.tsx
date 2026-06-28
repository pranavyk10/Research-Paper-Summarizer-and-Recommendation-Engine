"use client";

import { useMutation, useQuery } from "@tanstack/react-query";
import { History, Loader2, MessageSquare, Sparkles } from "lucide-react";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import { toast } from "sonner";
import { FaithfulnessBadge } from "@/components/papers/faithfulness-badge";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Textarea } from "@/components/ui/textarea";
import {
  getPaper,
  getSummaryHistory,
  summarizeFollowUp,
  summarizeFull,
} from "@/lib/api";
import type {
  RAGFollowUpResponse,
  SummarizeFullResponse,
  SummaryMode,
  SummaryOperation,
} from "@/lib/types";
import { sliderFirst } from "@/lib/utils";
import { useAuthStore } from "@/store/auth-store";
import { Markdown } from "@/components/shared/markdown";

interface QAItem {
  q: string;
  a: RAGFollowUpResponse;
}

export default function SummarizePaperPage() {
  const params = useParams();
  const arxivId = params.arxivId as string;
  const { isAuthenticated } = useAuthStore();

  const [maxWords, setMaxWords] = useState(200);
  const [mode, setMode] = useState<SummaryMode>("overview");
  const [operation, setOperation] = useState<SummaryOperation>("generate");
  const [forceRefresh, setForceRefresh] = useState(false);
  const [summary, setSummary] = useState<SummarizeFullResponse | null>(null);
  const [question, setQuestion] = useState("");
  const [qaHistory, setQaHistory] = useState<QAItem[]>([]);

  const paperQuery = useQuery({
    queryKey: ["paper", arxivId],
    queryFn: () => getPaper(arxivId, false),
  });

  const historyQuery = useQuery({
    queryKey: ["summary-history", arxivId],
    queryFn: () => getSummaryHistory(arxivId),
    enabled: isAuthenticated,
  });

  const summarizeMutation = useMutation({
    mutationFn: summarizeFull,
    onSuccess: (data) => {
      setSummary(data);
      toast.success(data.cached ? "Loaded cached summary" : "Summary generated");
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const followUpMutation = useMutation({
    mutationFn: summarizeFollowUp,
    onSuccess: (data) => {
      setQaHistory((prev) => [{ q: data.question, a: data }, ...prev]);
      setQuestion("");
      toast.success("Answer generated");
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const handleSummarize = () => {
    summarizeMutation.mutate({
      arxiv_id: arxivId,
      max_words: maxWords,
      mode,
      operation,
      existing_summary:
        operation === "shorten" || operation === "lengthen"
          ? summary?.summary
          : undefined,
      force_refresh: forceRefresh,
    });
  };

  const handleFollowUp = (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim() || !summary?.summary) return;
    followUpMutation.mutate({
      arxiv_id: arxivId,
      question: question.trim(),
      summary_context: summary.summary,
    });
  };

  const paper = paperQuery.data?.paper;
  const compression =
    summary && summary.original_length
      ? Math.round((1 - summary.summary_length / summary.original_length) * 100)
      : null;

  return (
    <div className="mx-auto max-w-3xl space-y-8">
      <div>
        <Link href={`/papers/${arxivId}`} className="text-sm text-primary hover:underline">
          ← Back to paper
        </Link>
        <h1 className="mt-2 font-heading text-3xl">Summarize Paper</h1>
        {paper && (
          <p className="mt-2 line-clamp-2 text-muted-foreground">{paper.title}</p>
        )}
      </div>

      <div className="space-y-6 rounded-xl border border-border/60 bg-card/40 p-6">
        <div className="grid gap-6 sm:grid-cols-2">
          <div className="space-y-3">
            <Label>Target length: {maxWords} words</Label>
            <Slider
              value={[maxWords]}
              onValueChange={(v) => setMaxWords(sliderFirst(v))}
              min={100}
              max={800}
              step={50}
            />
          </div>

          <div className="space-y-2">
            <Label>Summary mode</Label>
            <Select value={mode} onValueChange={(v) => v && setMode(v as SummaryMode)}>
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="overview">Overview</SelectItem>
                <SelectItem value="methodology">Methodology</SelectItem>
                <SelectItem value="results">Results</SelectItem>
                <SelectItem value="limitations">Limitations</SelectItem>
              </SelectContent>
            </Select>
          </div>

          <div className="space-y-2">
            <Label>Operation</Label>
            <Select
              value={operation}
              onValueChange={(v) => v && setOperation(v as SummaryOperation)}
            >
              <SelectTrigger>
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="generate">Generate</SelectItem>
                <SelectItem value="regenerate">Regenerate</SelectItem>
                <SelectItem value="shorten" disabled={!summary}>
                  Shorten
                </SelectItem>
                <SelectItem value="lengthen" disabled={!summary}>
                  Lengthen
                </SelectItem>
              </SelectContent>
            </Select>
          </div>

          <div className="flex items-center gap-3">
            <Switch checked={forceRefresh} onCheckedChange={setForceRefresh} />
            <Label>Force refresh (skip cache)</Label>
          </div>
        </div>

        <Button
          onClick={handleSummarize}
          disabled={summarizeMutation.isPending}
          className="w-full sm:w-auto"
        >
          {summarizeMutation.isPending ? (
            <>
              <Loader2 className="animate-spin" />
              Generating...
            </>
          ) : (
            <>
              <Sparkles className="h-4 w-4" />
              {operation === "generate" ? "Generate summary" : `${operation} summary`}
            </>
          )}
        </Button>
      </div>

      {summary && (
        <div className="rounded-xl border border-border/60 bg-card/40 p-6">
          <div className="mb-4 flex flex-wrap items-center gap-2">
            <Badge variant="secondary">{summary.mode}</Badge>
            {summary.cached && <Badge variant="outline">Cached</Badge>}
            <Badge variant="outline">{summary.source}</Badge>
            <FaithfulnessBadge
              score={summary.faithfulness_score}
              label={summary.faithfulness_label}
            />
            {compression !== null && (
              <span className="text-sm text-muted-foreground">
                {summary.summary_length} words · {compression}% compression ·{" "}
                {summary.chunks_used} chunks
              </span>
            )}
          </div>
          <Markdown content={summary.summary} className="leading-relaxed" />
        </div>
      )}

      {summary && (
        <div className="rounded-xl border border-border/60 bg-card/40 p-6">
          <div className="mb-4 flex items-center gap-2">
            <MessageSquare className="h-5 w-5 text-primary" />
            <h2 className="font-heading text-xl">Follow-up Q&A</h2>
          </div>
          <p className="mb-4 text-sm text-muted-foreground">
            Ask questions about this paper based on the generated summary.
          </p>
          <form onSubmit={handleFollowUp} className="space-y-3">
            <Textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="What are the main contributions?"
              rows={3}
            />
            <Button type="submit" disabled={followUpMutation.isPending || !question.trim()}>
              {followUpMutation.isPending ? "Thinking..." : "Ask"}
            </Button>
          </form>

          {qaHistory.length > 0 && (
            <div className="mt-6 space-y-4">
              {qaHistory.map((item, i) => (
                <div key={i} className="space-y-2">
                  <p className="text-sm font-medium text-primary">Q: {item.q}</p>
                  <div className="rounded-lg border-l-4 border-primary/50 bg-muted/20 px-4 py-3 text-sm leading-relaxed">
                    <Markdown content={item.a.answer} />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {isAuthenticated && historyQuery.data?.history?.length ? (
        <div className="rounded-xl border border-border/60 bg-card/40 p-6">
          <div className="mb-4 flex items-center gap-2">
            <History className="h-5 w-5 text-primary" />
            <h2 className="font-heading text-xl">Your summary history</h2>
          </div>
          <div className="space-y-3">
            {historyQuery.data.history.map((item, i) => (
              <div key={i} className="rounded-lg bg-muted/20 p-4">
                <div className="mb-2 flex flex-wrap gap-2">
                  <Badge variant="secondary">{item.mode}</Badge>
                  <span className="text-xs text-muted-foreground">
                    {item.max_words} words · {new Date(item.created_at).toLocaleDateString()}
                  </span>
                  <FaithfulnessBadge
                    score={item.faithfulness_score}
                    label={item.faithfulness_label}
                  />
                </div>
                <p className="line-clamp-3 text-sm">{item.summary}</p>
              </div>
            ))}
          </div>
        </div>
      ) : null}
    </div>
  );
}
