import { useSyncExternalStore } from 'react'

const isDark = () => document.documentElement.classList.contains('dark')
const subscribe = (listener: () => void) => {
  const observer = new MutationObserver(listener)
  observer.observe(document.documentElement, { attributeFilter: ['class'] })
  return () => observer.disconnect()
}
export const useDark = () => useSyncExternalStore(subscribe, isDark)
export function toggleTheme() {
  const dark = !isDark()
  document.documentElement.classList.toggle('dark', dark)
  localStorage.setItem('sentinel-theme', dark ? 'dark' : 'light')
}
export const cssVar = (name: string) => getComputedStyle(document.documentElement).getPropertyValue(name).trim()
