/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        navy: {
          950: '#070C16',
          900: '#0B132B',
          850: '#0E1A38',
          800: '#142247',
          700: '#1C2E5C',
          600: '#2A4078',
        },
        gold: {
          200: '#FDF0C6',
          300: '#F8E295',
          400: '#E5C460',
          500: '#D4AF37',
          600: '#B89225',
          700: '#947218',
        },
      },
      fontFamily: {
        serif: ['Merriweather', 'Georgia', 'serif'],
        sans: ['Inter', 'system-ui', 'sans-serif'],
      },
    },
  },
  plugins: [],
}
