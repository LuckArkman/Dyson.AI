FROM node:22-alpine AS build
WORKDIR /app

# Instalar dependências
COPY package.json package-lock.json* ./
RUN npm install

# Copiar código fonte e buildar
COPY . .
RUN npm run build

# Imagem final com Nginx
FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html

# Expor a porta 80 do Nginx
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
