// Runs before React so that a saved light theme does not flash dark.
const saved = localStorage.getItem('sentinel-theme')
document.documentElement.classList.toggle('dark', saved ? saved === 'dark' : true)
export {}
