"use client";

import { useMutation } from "@tanstack/react-query";
import { motion } from "framer-motion";
import { Bot, Send, User } from "lucide-react";
import { useState } from "react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Slider } from "@/components/ui/slider";
import { Textarea } from "@/components/ui/textarea";
import { askRAG } from "@/lib/api";
import type { RAGResponse } from "@/lib/types";
import { sliderFirst } from "@/lib/utils";
import { Markdown } from "@/components/shared/markdown";

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  response?: RAGResponse;
}

export default function AskPage() {
  const [question, setQuestion] = useState("");
  const [topK, setTopK] = useState(5);
  const [category, setCategory] = useState("");
  const [messages, setMessages] = useState<ChatMessage[]>([]);

  const askMutation = useMutation({
    mutationFn: askRAG,
    onSuccess: (data) => {
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: data.answer, response: data },
      ]);
      setQuestion("");
    },
    onError: (err: Error) => toast.error(err.message),
  });

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;

    const userMessage: ChatMessage = { role: "user", content: question.trim() };
    setMessages((prev) => [...prev, userMessage]);

    const filters: Record<string, string> = {};
    if (category) filters.category = category;

    askMutation.mutate({
      question: question.trim(),
      top_k: topK,
      filters: Object.keys(filters).length ? filters : undefined,
    });
  };

  return (
    <div className="mx-auto flex h-[calc(100vh-8rem)] max-w-5xl flex-col gap-6 lg:flex-row">
      <aside className="w-full shrink-0 space-y-4 rounded-xl border border-border/60 bg-card/40 p-5 lg:w-64">
        <h2 className="font-heading text-lg">RAG Settings</h2>
        <div className="space-y-3">
          <Label>Top-K chunks: {topK}</Label>
          <Slider value={[topK]} onValueChange={(v) => setTopK(sliderFirst(v))} min={1} max={20} step={1} />
        </div>
        <div className="space-y-2">
          <Label>Category filter</Label>
          <Input
            value={category}
            onChange={(e) => setCategory(e.target.value)}
            placeholder="cs.AI"
          />
        </div>
        <p className="text-xs text-muted-foreground">
          Answers are grounded in retrieved paper chunks from your indexed corpus.
        </p>
      </aside>

      <div className="flex min-h-0 flex-1 flex-col rounded-xl border border-border/60 bg-card/40">
        <ScrollArea className="flex-1 p-4">
          {messages.length === 0 ? (
            <div className="flex h-full min-h-[300px] flex-col items-center justify-center text-center">
              <Bot className="mb-4 h-12 w-12 text-primary" />
              <h2 className="font-heading text-xl">Ask about your papers</h2>
              <p className="mt-2 max-w-md text-sm text-muted-foreground">
                e.g. &quot;What are the latest advances in retrieval-augmented generation?&quot;
              </p>
            </div>
          ) : (
            <div className="space-y-6">
              {messages.map((msg, i) => (
                <motion.div
                  key={i}
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  className={`flex gap-3 ${msg.role === "user" ? "justify-end" : ""}`}
                >
                  {msg.role === "assistant" && (
                    <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-primary/15">
                      <Bot className="h-4 w-4 text-primary" />
                    </div>
                  )}
                  <div
                    className={`max-w-[85%] space-y-3 ${
                      msg.role === "user"
                        ? "rounded-2xl rounded-tr-sm bg-primary px-4 py-3 text-primary-foreground"
                        : ""
                    }`}
                  >
                    {msg.role === "user" ? (
                      <div className="flex items-start gap-2">
                        <p className="text-sm">{msg.content}</p>
                        <User className="h-4 w-4 shrink-0 opacity-70" />
                      </div>
                    ) : (
                      <>
                        <Markdown content={msg.content} className="leading-relaxed" />
                        {msg.response?.sources?.length ? (
                          <div className="space-y-2">
                            <p className="text-xs font-medium text-muted-foreground">Sources</p>
                            {msg.response.sources.map((src) => (
                              <div
                                key={src.arxiv_id}
                                className="rounded-lg border border-border/60 bg-muted/20 p-3"
                              >
                                <div className="flex flex-wrap items-center gap-2">
                                  <Badge variant="outline">#{src.rank}</Badge>
                                  <span className="text-xs text-emerald-400">
                                    {(src.score * 100).toFixed(1)}% relevance
                                  </span>
                                </div>
                                <p className="mt-1 text-sm font-medium">{src.title}</p>
                                <p className="mt-1 line-clamp-2 text-xs text-muted-foreground">
                                  {src.abstract}
                                </p>
                                <Badge variant="outline" className="mt-2 font-mono text-xs">
                                  arXiv:{src.arxiv_id}
                                </Badge>
                              </div>
                            ))}
                          </div>
                        ) : null}
                      </>
                    )}
                  </div>
                </motion.div>
              ))}
              {askMutation.isPending && (
                <div className="flex items-center gap-2 text-sm text-muted-foreground">
                  <Bot className="h-4 w-4 animate-pulse text-primary" />
                  Searching corpus and generating answer...
                </div>
              )}
            </div>
          )}
        </ScrollArea>

        <form
          onSubmit={handleSubmit}
          className="flex gap-2 border-t border-border/60 p-4"
        >
          <Textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a question about your paper corpus..."
            rows={2}
            className="min-h-0 flex-1 resize-none"
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSubmit(e);
              }
            }}
          />
          <Button
            type="submit"
            size="icon-lg"
            disabled={askMutation.isPending || !question.trim()}
          >
            <Send className="h-4 w-4" />
          </Button>
        </form>
      </div>
    </div>
  );
}
