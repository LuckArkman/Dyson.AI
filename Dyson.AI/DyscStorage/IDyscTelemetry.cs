using System;

namespace Galileu.Node.DyscStorage;

/// <summary>
/// Interface para observabilidade e injeção de throttling no Kernel DYSC.
/// Permite medir o tempo e volume de dados de cada operação, e simular
/// hardwares mais lentos via atrasos injetados.
/// </summary>
public interface IDyscTelemetry
{
    /// <summary>
    /// Notifica que uma quantidade de bytes foi lida do arquivo físico via mmap
    /// durante a computação. O provedor pode bloquear (Thread.Sleep) para
    /// simular limites de banda magnética (HDD) ou estado sólido (SATA/NVMe).
    /// </summary>
    void RecordReadVolume(long bytesRead);

    /// <summary>
    /// Notifica o início de uma camada (forward ou backward).
    /// Retorna um objeto IDisposable que registra o fim ao ser descartado.
    /// </summary>
    IDisposable BeginLayerScope(int layerIndex, string operation);
}
