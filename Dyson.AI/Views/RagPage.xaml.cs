using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using System.Windows.Input;
using Dyson.AI.Services;
using Microsoft.Maui.Controls;

namespace Dyson.AI.Views
{
    public partial class RagPage : ContentPage
    {
        private RagService? _ragService;
        private string _activeTab = "manual"; // "manual", "csv", "parquet"
        private string? _selectedFilePath;
        private List<PromptResponsePair> _fileLoadedDataset = new();

        public ObservableCollection<KnowledgeItem> Items { get; set; } = new();
        public ObservableCollection<PromptResponsePair> PendingPairs { get; set; } = new();

        public ICommand DeleteCommand { get; }
        public ICommand RemovePendingCommand { get; }

        public RagPage()
        {
            InitializeComponent();
            
            DeleteCommand = new Command<string>(async (id) => await DeleteKnowledgeAsync(id));
            RemovePendingCommand = new Command<PromptResponsePair>((pair) => RemovePendingPair(pair));

            BindingContext = this;
        }

        protected override async void OnAppearing()
        {
            base.OnAppearing();
            
            _ragService = Application.Current?.Handler?.MauiContext?.Services.GetService<RagService>();
            
            if (_ragService != null)
            {
                await _ragService.InitializeAsync();
                RefreshList();
            }
        }

        private void RefreshList()
        {
            if (_ragService == null) return;

            Items.Clear();
            foreach (var item in _ragService.KnowledgeBase.OrderByDescending(i => i.Timestamp))
            {
                Items.Add(item);
            }

            CountLabel.Text = $"{Items.Count} {(Items.Count == 1 ? "bloco" : "blocos")}";
            EmptyStateView.IsVisible = Items.Count == 0;
            KnowledgeList.IsVisible = Items.Count > 0;
            KnowledgeList.ItemsSource = Items;
        }

        // --- TAB MANAGEMENT ---
        private void OnTabManualClicked(object sender, EventArgs e)
        {
            _activeTab = "manual";
            UpdateTabStyles();
            ManualPanel.IsVisible = true;
            FilePanel.IsVisible = false;
            PendingListHeader.IsVisible = PendingPairs.Count > 0;
        }

        private void OnTabCsvClicked(object sender, EventArgs e)
        {
            _activeTab = "csv";
            UpdateTabStyles();
            ManualPanel.IsVisible = false;
            FilePanel.IsVisible = true;
            PendingListHeader.IsVisible = false;
            FilePanelTitle.Text = "IMPORTAR DATASET CSV";
            FileSelectLabel.Text = "Selecionar arquivo CSV (.csv)";
            ResetFileSelection();
        }

        private void OnTabParquetClicked(object sender, EventArgs e)
        {
            _activeTab = "parquet";
            UpdateTabStyles();
            ManualPanel.IsVisible = false;
            FilePanel.IsVisible = true;
            PendingListHeader.IsVisible = false;
            FilePanelTitle.Text = "IMPORTAR DATASET PARQUET";
            FileSelectLabel.Text = "Selecionar arquivo PARQUET (.parquet)";
            ResetFileSelection();
        }

        private void UpdateTabStyles()
        {
            TabManualBtn.BackgroundColor = _activeTab == "manual" ? Color.FromArgb("#22FFFFFF") : Colors.Transparent;
            TabManualBtn.TextColor = _activeTab == "manual" ? Colors.White : Colors.Gray;

            TabCsvBtn.BackgroundColor = _activeTab == "csv" ? Color.FromArgb("#22FFFFFF") : Colors.Transparent;
            TabCsvBtn.TextColor = _activeTab == "csv" ? Colors.White : Colors.Gray;

            TabParquetBtn.BackgroundColor = _activeTab == "parquet" ? Color.FromArgb("#22FFFFFF") : Colors.Transparent;
            TabParquetBtn.TextColor = _activeTab == "parquet" ? Colors.White : Colors.Gray;
        }

        private void ResetFileSelection()
        {
            _selectedFilePath = null;
            _fileLoadedDataset.Clear();
            FileStatusTxt.Text = "Nenhum arquivo carregado.";
            FileSelectDesc.Text = "O arquivo deve conter as colunas 'prompt' e 'response'";
        }

        // --- MANUAL PAIR CRUD ---
        private void OnAddPairClicked(object sender, EventArgs e)
        {
            var prompt = PromptInput.Text;
            var response = ResponseInput.Text;

            if (string.IsNullOrWhiteSpace(prompt) || string.IsNullOrWhiteSpace(response))
            {
                DisplayAlert("Dados Incompletos", "Por favor, preencha a Pergunta e a Resposta antes de adicionar.", "OK");
                return;
            }

            PendingPairs.Add(new PromptResponsePair { Prompt = prompt.Trim(), Response = response.Trim() });
            
            PromptInput.Text = string.Empty;
            ResponseInput.Text = string.Empty;

            PendingListHeader.IsVisible = true;
            PendingPairsList.ItemsSource = PendingPairs;
        }

        private void RemovePendingPair(PromptResponsePair pair)
        {
            if (PendingPairs.Contains(pair))
            {
                PendingPairs.Remove(pair);
                PendingListHeader.IsVisible = PendingPairs.Count > 0;
            }
        }

        // --- FILE PICKER (CSV & Parquet) ---
        private async void OnSelectFileClicked(object sender, EventArgs e)
        {
            if (_ragService == null) return;

            try
            {
                var fileType = new FilePickerFileType(new Dictionary<DevicePlatform, IEnumerable<string>>
                {
                    { DevicePlatform.WinUI, _activeTab == "csv" ? new[] { ".csv" } : new[] { ".parquet" } },
                    { DevicePlatform.Android, _activeTab == "csv" ? new[] { "text/csv" } : new[] { "application/octet-stream" } },
                    { DevicePlatform.iOS, _activeTab == "csv" ? new[] { "public.comma-separated-values-text" } : new[] { "public.data" } },
                    { DevicePlatform.MacCatalyst, _activeTab == "csv" ? new[] { "public.comma-separated-values-text" } : new[] { "public.data" } }
                });

                var result = await FilePicker.Default.PickAsync(new PickOptions
                {
                    PickerTitle = _activeTab == "csv" ? "Selecione o arquivo CSV" : "Selecione o arquivo Parquet",
                    FileTypes = fileType
                });

                if (result != null)
                {
                    _selectedFilePath = result.FullPath;
                    FileSelectLabel.Text = result.FileName;
                    FileStatusTxt.Text = "⌛ Lendo e analisando colunas...";

                    // Parse file on background thread to prevent UI freezing
                    await Task.Run(async () =>
                    {
                        if (_activeTab == "csv")
                        {
                            _fileLoadedDataset = await _ragService.ReadCsvFileAsync(_selectedFilePath);
                        }
                        else
                        {
                            _fileLoadedDataset = await _ragService.ReadParquetFileAsync(_selectedFilePath);
                        }
                    });

                    FileStatusTxt.Text = $"✅ {_fileLoadedDataset.Count} pares 'prompt' e 'response' prontos!";
                    FileSelectDesc.Text = $"Caminho: {result.FullPath}";
                }
            }
            catch (Exception ex)
            {
                ResetFileSelection();
                await DisplayAlert("Erro de Leitura", $"Falha ao abrir arquivo: {ex.Message}", "OK");
            }
        }

        // --- TRAINING CONTROLS ---
        private void OnEpochsChanged(object sender, ValueChangedEventArgs e)
        {
            EpochsLabel.Text = $"{(int)e.NewValue} {(e.NewValue == 1 ? "época" : "épocas")}";
        }

        private async void OnStartRagClicked(object sender, EventArgs e)
        {
            if (_ragService == null) return;

            List<PromptResponsePair> dataset;

            if (_activeTab == "manual")
            {
                dataset = PendingPairs.ToList();
            }
            else
            {
                dataset = _fileLoadedDataset;
            }

            if (dataset == null || dataset.Count == 0)
            {
                await DisplayAlert("Dataset Vazio", "Por favor, adicione pares manuais ou carregue um arquivo válido antes de rodar o RAG.", "OK");
                return;
            }

            int epochs = (int)EpochsStepper.Value;

            // UI Adjustments (Lock buttons & forms)
            StartRagBtn.IsEnabled = false;
            EpochsStepper.IsEnabled = false;
            TabManualBtn.IsEnabled = false;
            TabCsvBtn.IsEnabled = false;
            TabParquetBtn.IsEnabled = false;
            ProgressCard.IsVisible = true;

            try
            {
                // Run epoch training event
                await _ragService.RunRagEventAsync(dataset, epochs, (progress) =>
                {
                    MainThread.BeginInvokeOnMainThread(() =>
                    {
                        ProgressStatusLabel.Text = $"Época {progress.Epoch}/{progress.MaxEpochs} • Registro {progress.PairIndex}/{progress.TotalPairs}";
                        LossLabel.Text = $"Loss: {progress.CurrentLoss:F4}";
                        ProgressActivePrompt.Text = $"Processando: \"{progress.CurrentPrompt}\"";
                        RagProgress.Progress = progress.Progress;
                    });
                });

                // Clear temporary training states
                PendingPairs.Clear();
                PendingListHeader.IsVisible = false;
                ResetFileSelection();
                RefreshList();

                await DisplayAlert("RAG Finalizado! 🧠", "O evento RAG concluiu com sucesso! O cérebro Dyson foi alimentado semânticamente.", "Excelente");
            }
            catch (Exception ex)
            {
                await DisplayAlert("Erro no Evento RAG", $"Falha ao treinar modelo localmente: {ex.Message}", "OK");
            }
            finally
            {
                // Unlock UI
                StartRagBtn.IsEnabled = true;
                EpochsStepper.IsEnabled = true;
                TabManualBtn.IsEnabled = true;
                TabCsvBtn.IsEnabled = true;
                TabParquetBtn.IsEnabled = true;
                ProgressCard.IsVisible = false;
            }
        }

        private async Task DeleteKnowledgeAsync(string id)
        {
            if (_ragService == null) return;

            bool confirm = await DisplayAlert("Excluir Bloco", "Deseja remover este fragmento do cérebro DysonAI?", "Sim", "Cancelar");
            if (confirm)
            {
                await _ragService.DeleteKnowledgeAsync(id);
                RefreshList();
            }
        }

        // --- NAVIGATION ROUTING ---
        private async void NavigateToChat(object sender, TappedEventArgs e)
        {
            await Shell.Current.GoToAsync("//ChatPage");
        }

        private async void NavigateToBank(object sender, TappedEventArgs e)
        {
            await Shell.Current.GoToAsync("//BankPage");
        }

        private async void NavigateToHistory(object sender, TappedEventArgs e)
        {
            await Shell.Current.GoToAsync("//HistoryPage");
        }

        private async void NavigateToRag(object sender, TappedEventArgs e)
        {
            await Shell.Current.GoToAsync("//RagPage");
        }

        private async void NavigateToNode(object sender, TappedEventArgs e)
        {
            await Shell.Current.GoToAsync("//NodeSettingsPage");
        }
    }
}
