FROM oven/bun:alpine AS builder
WORKDIR /build
COPY package.json bun.lockb* ./
RUN bun install --production

FROM oven/bun:alpine
WORKDIR /app
COPY --from=builder /build/node_modules ./node_modules
COPY src/ src/
COPY static/ static/
COPY tsconfig.json .
RUN mkdir -p data
EXPOSE 3029
CMD ["bun", "run", "src/index.ts"]
