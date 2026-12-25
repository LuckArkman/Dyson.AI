using Akka.Actor;
using Dtos;
using System.Linq;
using System;

namespace Services;

public class RegistryActor : ReceiveActor
{
    private readonly NodeRegistryService _registryService;

    public RegistryActor(NodeRegistryService registryService)
    {
        _registryService = registryService;

        ReceiveAsync<Messages.RegisterRemoteNode>(async msg => 
        {
            Console.WriteLine($"[RegistryActor] Nó Remoto registrando-se via Akka.NET: {Sender.Path}");
            
            // Registra o nó com suas especializações
            _registryService.RegisterNode(Sender, msg.WalletAddress, Sender.Path.Address.ToString(), msg.Specializations);
            
            // Confirma o registro para o nó
            Sender.Tell(new Messages.RemoteNodeRegistered(Sender));
        });
        
        ReceiveAsync<Messages.RequestPeers>(async msg => 
        {
            // Busca outros nós na mesma especialização (excluindo o remetente)
            var nodes = _registryService.FindNodesBySpecialization(msg.Specialization);
            var peers = nodes.Select(n => n.ActorRef)
                             .Where(r => r.Path != Sender.Path)
                             .ToList();
                                        
            Sender.Tell(new Messages.PeerList(peers));
        });
    }
}
