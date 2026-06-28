"use client";

import { useMutation } from "@tanstack/react-query";
import { FileText } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { FaithfulnessBadge } from "@/components/papers/faithfulness-badge";
import { Button } from "@/components/ui/button";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Textarea } from "@/components/ui/textarea";
import { summarizeText } from "@/lib/api";
import type { SummarizeResponse } from "@/lib/types";
import { sliderFirst } from "@/lib/utils";
import { Markdown } from "@/components/shared/markdown";

export default function SummarizeTextPage() {
  const [text, setText] = useState("");
  const [maxLength, setMaxLength] = useState(150);
  const [minLength, setMinLength] = useState(50);
  const [result, setResult] = useState<SummarizeResponse | null>(null);

  const summarizeMutation = useMutation({
    mutationFn: summarizeText,
    onSuccess: (data) => {
      setResult(data);
      toast.success("Summary generated");
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!text.trim()) return;
    summarizeMutation.mutate({
      text: text.trim(),
      max_length: maxLength,
      min_length: minLength,
    });
  };

  return (
    <div className="mx-auto max-w-3xl space-y-8">
      <div>
        <h1 className="font-heading text-3xl">Summarize Text</h1>
        <p className="mt-2 text-muted-foreground">
          Paste any research text to generate a concise AI summary.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="space-y-6 rounded-xl border border-border/60 bg-card/40 p-6"
      >
        <div className="space-y-2">
          <Label htmlFor="text">Text to summarize</Label>
          <Textarea
            id="text"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Paste abstract or paper excerpt..."
            rows={10}
            required
          />
        </div>

        <div className="grid gap-6 sm:grid-cols-2">
          <div className="space-y-3">
            <Label>Max words: {maxLength}</Label>
            <Slider
              value={[maxLength]}
              onValueChange={(v) => setMaxLength(sliderFirst(v))}
              min={50}
              max={800}
              step={10}
            />
          </div>
          <div className="space-y-3">
            <Label>Min words: {minLength}</Label>
            <Slider
              value={[minLength]}
              onValueChange={(v) => setMinLength(sliderFirst(v))}
              min={30}
              max={200}
              step={10}
            />
          </div>
        </div>

        <Button type="submit" disabled={summarizeMutation.isPending}>
          {summarizeMutation.isPending ? "Summarizing..." : "Generate summary"}
        </Button>
      </form>

      {result && (
        <div className="rounded-xl border border-border/60 bg-card/40 p-6">
          <div className="mb-4 flex flex-wrap items-center gap-2">
            <FileText className="h-5 w-5 text-primary" />
            <span className="font-medium">Summary</span>
            <FaithfulnessBadge
              score={result.faithfulness_score}
              label={result.faithfulness_label}
            />
            <span className="text-sm text-muted-foreground">
              {result.summary_length} / {result.original_length} words
            </span>
          </div>
          <Markdown content={result.summary} className="leading-relaxed" />
        </div>
      )}
    </div>
  );
}
