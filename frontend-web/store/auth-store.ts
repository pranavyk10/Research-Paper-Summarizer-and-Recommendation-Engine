"use client";

import { create } from "zustand";
import { getMe, login as apiLogin, logout as apiLogout, register as apiRegister } from "@/lib/api";
import { getToken } from "@/lib/auth";
import type { UserProfile } from "@/lib/types";

interface AuthState {
  user: UserProfile | null;
  isLoading: boolean;
  isAuthenticated: boolean;
  login: (email: string, password: string) => Promise<void>;
  register: (email: string, password: string) => Promise<void>;
  logout: () => void;
  fetchUser: () => Promise<void>;
  hydrate: () => Promise<void>;
}

export const useAuthStore = create<AuthState>((set) => ({
  user: null,
  isLoading: true,
  isAuthenticated: false,

  login: async (email, password) => {
    await apiLogin(email, password);
    const user = await getMe();
    set({ user, isAuthenticated: true, isLoading: false });
  },

  register: async (email, password) => {
    const result = await apiRegister(email, password);
    set({ user: result.user, isAuthenticated: true, isLoading: false });
  },

  logout: () => {
    apiLogout();
    set({ user: null, isAuthenticated: false, isLoading: false });
  },

  fetchUser: async () => {
    const token = getToken();
    if (!token) {
      set({ user: null, isAuthenticated: false, isLoading: false });
      return;
    }
    try {
      const user = await getMe();
      set({ user, isAuthenticated: true, isLoading: false });
    } catch {
      apiLogout();
      set({ user: null, isAuthenticated: false, isLoading: false });
    }
  },

  hydrate: async () => {
    set({ isLoading: true });
    await useAuthStore.getState().fetchUser();
  },
}));
