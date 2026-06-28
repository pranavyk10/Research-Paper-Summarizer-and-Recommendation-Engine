import {
  BookOpen,
  FolderOpen,
  Home,
  MessageSquare,
  Search,
  Sparkles,
  Target,
} from "lucide-react";

export const navItems = [
  { href: "/", label: "Home", icon: Home },
  { href: "/search", label: "Search", icon: Search },
  { href: "/library", label: "Library", icon: BookOpen },
  { href: "/recommend", label: "Recommend", icon: Target },
  { href: "/summarize", label: "Summarize", icon: Sparkles },
  { href: "/ask", label: "Ask", icon: MessageSquare },
  { href: "/collections", label: "Collections", icon: FolderOpen },
];
