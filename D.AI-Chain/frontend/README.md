# daichain_web — Front-end DAI Chain (Flutter Web)

App Flutter Web da plataforma **Aethom / DAI Chain**, hospedado em `D.AI-Chain/frontend/`.

Plano: [`../docs/PLANO_FRONTEND_FLUTTER_WEB_40_SPRINTS.md`](../docs/PLANO_FRONTEND_FLUTTER_WEB_40_SPRINTS.md)

## Pré-requisitos

- Flutter SDK (testado: 3.44 / Dart 3.12)
- Chrome/Chromium para `flutter run -d chrome`  
  Neste host: `export CHROME_EXECUTABLE=/usr/bin/google-chrome-stable`

## Comandos

```bash
cd D.AI-Chain/frontend
flutter pub get
flutter analyze
flutter test
flutter run -d chrome --web-port=8088
# ou build estático:
flutter build web --release
# artefato: build/web/
```

## Estrutura (`lib/`)

| Pasta | Uso |
|-------|-----|
| `app/` | `DaiChainWebApp`, router |
| `core/` | config, utilitários |
| `data/` | HTTP / storage (sprints seguintes) |
| `domain/` | entidades |
| `features/` | páginas por módulo |
| `ui/` | tema Aethom e componentes |

## Sprint 01

Bootstrap concluído: tema escuro mínimo, Home placeholder, smoke test, build web.
Sem integração API nesta sprint.
