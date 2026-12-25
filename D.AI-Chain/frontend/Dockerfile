# Multi-stage Dockerfile para daichain_web (Flutter Web)
# Stage 1: Build
FROM ghcr.io/cirruslabs/flutter:stable AS builder

WORKDIR /app

# Cache de dependências do Flutter
COPY pubspec.yaml pubspec.lock* ./
RUN flutter pub get

# Compilação para Web Release
COPY . .
RUN flutter build web --release

# Stage 2: Nginx Alpine de Produção
FROM nginx:alpine AS runner

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/build/web /usr/share/nginx/html

EXPOSE 80

HEALTHCHECK --interval=15s --timeout=5s --retries=3 \
  CMD wget --quiet --tries=1 --spider http://localhost/ || exit 1

CMD ["nginx", "-g", "daemon off;"]
