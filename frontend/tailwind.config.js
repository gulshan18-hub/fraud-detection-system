/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        paper: "#F6F7FA",
        panel: "#FFFFFF",
        ink: {
          900: "#12172B",
          700: "#252C46",
          600: "#4A5170",
          400: "#8890AC",
        },
        line: "#DCDFE8",
        safe: { DEFAULT: "#1E8E6E", bg: "#E6F3EF" },
        watch: { DEFAULT: "#B7791F", bg: "#FBF1DF" },
        alert: { DEFAULT: "#C4344A", bg: "#FBE7EA" },
      },
      fontFamily: {
        sans: ["'IBM Plex Sans'", "system-ui", "sans-serif"],
        mono: ["'IBM Plex Mono'", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};
