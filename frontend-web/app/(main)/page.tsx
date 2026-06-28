"use client";

import { useQuery } from "@tanstack/react-query";
import { motion } from "framer-motion";
import {
  ArrowRight,
  BookOpen,
  MessageSquare,
  Search,
  Sparkles,
  Target,
} from "lucide-react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";
import { PaperGrid } from "@/components/papers/paper-grid";
import { PaperGridSkeleton } from "@/components/papers/paper-skeleton";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { listPapers } from "@/lib/api";

const features = [
  {
    icon: Search,
    title: "Search arXiv",
    description: "Find papers by keyword, category, and date with automatic indexing.",
    href: "/search",
  },
  {
    icon: Sparkles,
    title: "RAG Summaries",
    description: "Generate faithful, length-controlled summaries from full paper text.",
    href: "/summarize",
  },
  {
    icon: Target,
    title: "Recommendations",
    description: "Discover similar papers using semantic embeddings and MMR.",
    href: "/recommend",
  },
  {
    icon: MessageSquare,
    title: "Ask AI",
    description: "Query your paper corpus with grounded RAG answers and citations.",
    href: "/ask",
  },
];

export default function HomePage() {
  const router = useRouter();
  const [query, setQuery] = useState("");

  const recentQuery = useQuery({
    queryKey: ["papers", "recent"],
    queryFn: () => listPapers({ limit: 5, sort_by: "-published" }),
  });

  const handleSearch = (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    router.push(`/search?q=${encodeURIComponent(query.trim())}`);
  };

  return (
    <div className="mx-auto max-w-6xl space-y-16">
      <section className="relative pt-8 text-center lg:pt-16">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
        >
          <p className="mb-4 text-sm font-medium tracking-widest text-primary uppercase">
            RAG-Powered Research Assistant
          </p>
          <h1 className="font-heading text-4xl leading-tight font-normal tracking-tight md:text-6xl">
            Understand research papers
            <br />
            <span className="text-primary">in minutes, not hours</span>
          </h1>
          <p className="mx-auto mt-6 max-w-2xl text-lg text-muted-foreground">
            Search arXiv, generate grounded summaries, find similar papers, and ask
            questions across your indexed corpus — all powered by retrieval-augmented generation.
          </p>

          <form
            onSubmit={handleSearch}
            className="mx-auto mt-10 flex max-w-xl flex-col gap-3 sm:flex-row"
          >
            <Input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder='Try "retrieval augmented generation"...'
              className="h-12 flex-1 text-base"
            />
            <Button type="submit" size="lg" className="h-12 px-8">
              Search
              <ArrowRight className="h-4 w-4" />
            </Button>
          </form>
        </motion.div>
      </section>

      <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {features.map((feature, i) => (
          <motion.div
            key={feature.title}
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.1 + i * 0.08 }}
          >
            <Link
              href={feature.href}
              className="block h-full rounded-xl border border-border/60 bg-card/40 p-5 transition-all hover:border-primary/30 hover:bg-card/60"
            >
              <feature.icon className="mb-3 h-6 w-6 text-primary" />
              <h3 className="font-heading text-lg">{feature.title}</h3>
              <p className="mt-2 text-sm text-muted-foreground">{feature.description}</p>
            </Link>
          </motion.div>
        ))}
      </section>

      <section>
        <div className="mb-6 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <BookOpen className="h-5 w-5 text-primary" />
            <h2 className="font-heading text-2xl">Recent papers</h2>
          </div>
          <Button variant="ghost" nativeButton={false} render={<Link href="/library" />}>
            View library
            <ArrowRight className="h-4 w-4" />
          </Button>
        </div>

        {recentQuery.isLoading ? (
          <PaperGridSkeleton count={3} />
        ) : recentQuery.data?.papers?.length ? (
          <PaperGrid papers={recentQuery.data.papers} />
        ) : (
          <p className="text-center text-muted-foreground">
            No papers in library yet.{" "}
            <Link href="/search" className="text-primary hover:underline">
              Search arXiv
            </Link>{" "}
            to get started.
          </p>
        )}
      </section>
    </div>
  );
}
