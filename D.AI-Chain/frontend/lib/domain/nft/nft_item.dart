import 'package:equatable/equatable.dart';

/// Modelo de NFT do usuário registrado na DAI Chain (C08 • Sprint 33).
class NftItem extends Equatable {
  const NftItem({
    required this.tokenId,
    required this.name,
    this.description = '',
    this.metadataUri = '',
    this.amountOwned = 1,
    this.creatorAddress,
    this.contractAddress,
  });

  final String tokenId;
  final String name;
  final String description;
  final String metadataUri;
  final int amountOwned;
  final String? creatorAddress;
  final String? contractAddress;

  /// Retorna o identificador formatado de forma amigável (ex.: 0xNFTabc...123).
  String get shortTokenId {
    if (tokenId.length <= 16) return tokenId;
    return '${tokenId.substring(0, 8)}...${tokenId.substring(tokenId.length - 6)}';
  }

  /// Retorna a URI ou gerador determinístico de imagem para exibição.
  String get displayImageUri {
    if (metadataUri.startsWith('http://') || metadataUri.startsWith('https://')) {
      return metadataUri;
    }
    // Fallback amigável determinístico para NFTs de teste na rede
    return 'https://api.dicebear.com/7.x/identicon/png?seed=${Uri.encodeComponent(tokenId)}';
  }

  factory NftItem.fromJson(Map<String, dynamic> json) {
    return NftItem(
      tokenId: (json['tokenId'] ?? json['TokenId'] ?? '').toString(),
      name: (json['name'] ?? json['Name'] ?? 'NFT Sem Nome').toString(),
      description: (json['description'] ?? json['Description'] ?? '').toString(),
      metadataUri: (json['metadataUri'] ?? json['MetadataUri'] ?? '').toString(),
      amountOwned: (json['amountOwned'] ?? json['AmountOwned'] ?? 1) as int,
      creatorAddress: json['creatorAddress']?.toString(),
      contractAddress: json['contractAddress']?.toString(),
    );
  }

  Map<String, dynamic> toJson() {
    return {
      'tokenId': tokenId,
      'name': name,
      'description': description,
      'metadataUri': metadataUri,
      'amountOwned': amountOwned,
      if (creatorAddress != null) 'creatorAddress': creatorAddress,
      if (contractAddress != null) 'contractAddress': contractAddress,
    };
  }

  @override
  List<Object?> get props => [
        tokenId,
        name,
        description,
        metadataUri,
        amountOwned,
        creatorAddress,
        contractAddress,
      ];
}
