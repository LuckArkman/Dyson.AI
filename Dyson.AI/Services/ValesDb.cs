using Newtonsoft.Json;

namespace Dyson.AI.Services
{
    public class ValesDb
    {
        private readonly string _filePath;
        private readonly ReaderWriterLockSlim _lock = new();
        private List<ValesRecord> _records = new();

        public int Count
        {
            get
            {
                _lock.EnterReadLock();
                try { return _records.Count; }
                finally { _lock.ExitReadLock(); }
            }
        }

        public ValesDb(string dbName = "vales_vector_store.db")
        {
            _filePath = Path.Combine(FileSystem.AppDataDirectory, dbName);
            Load();
        }

        public void Load()
        {
            _lock.EnterWriteLock();
            try
            {
                if (File.Exists(_filePath))
                {
                    string json = File.ReadAllText(_filePath);
                    _records = JsonConvert.DeserializeObject<List<ValesRecord>>(json) ?? new();
                }
                else
                {
                    _records = new();
                }
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"[ValesDB Error] Failed to load store: {ex.Message}");
                _records = new();
            }
            finally
            {
                _lock.ExitWriteLock();
            }
        }

        public void Save()
        {
            _lock.EnterReadLock();
            try
            {
                string json = JsonConvert.SerializeObject(_records, Formatting.Indented);
                File.WriteAllText(_filePath, json);
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"[ValesDB Error] Failed to save store: {ex.Message}");
            }
            finally
            {
                _lock.ExitReadLock();
            }
        }

        public void Insert(string id, float[] embedding, string payload)
        {
            _lock.EnterWriteLock();
            try
            {
                _records.RemoveAll(r => r.Id == id);
                _records.Add(new ValesRecord
                {
                    Id = id,
                    Embedding = embedding,
                    Payload = payload,
                    Timestamp = DateTime.UtcNow
                });
            }
            finally
            {
                _lock.ExitWriteLock();
            }
            Save();
        }

        public bool Delete(string id)
        {
            bool removed = false;
            _lock.EnterWriteLock();
            try
            {
                int count = _records.RemoveAll(r => r.Id == id);
                removed = count > 0;
            }
            finally
            {
                _lock.ExitWriteLock();
            }
            if (removed) Save();
            return removed;
        }

        public void Clear()
        {
            _lock.EnterWriteLock();
            try
            {
                _records.Clear();
            }
            finally
            {
                _lock.ExitWriteLock();
            }
            Save();
        }

        public List<ValesRecord> GetAll()
        {
            _lock.EnterReadLock();
            try
            {
                return _records.ToList();
            }
            finally
            {
                _lock.ExitReadLock();
            }
        }

        public List<ValesSearchResult> Search(float[] queryVector, int topK = 3, DistanceMetric metric = DistanceMetric.Cosine)
        {
            _lock.EnterReadLock();
            try
            {
                if (_records.Count == 0) return new();

                var results = new List<ValesSearchResult>();

                foreach (var record in _records)
                {
                    double distance = CalculateDistance(queryVector, record.Embedding, metric);
                    results.Add(new ValesSearchResult
                    {
                        Record = record,
                        Score = distance
                    });
                }

                if (metric == DistanceMetric.Cosine || metric == DistanceMetric.DotProduct)
                {
                    return results.OrderByDescending(r => r.Score).Take(topK).ToList();
                }
                else
                {
                    return results.OrderBy(r => r.Score).Take(topK).ToList();
                }
            }
            finally
            {
                _lock.ExitReadLock();
            }
        }

        private double CalculateDistance(float[] vecA, float[] vecB, DistanceMetric metric)
        {
            if (vecA.Length != vecB.Length) return double.MaxValue;

            switch (metric)
            {
                case DistanceMetric.Cosine:
                    return CosineSimilarity(vecA, vecB);

                case DistanceMetric.Euclidean:
                    return EuclideanDistance(vecA, vecB);

                case DistanceMetric.Manhattan:
                    return ManhattanDistance(vecA, vecB);

                case DistanceMetric.DotProduct:
                    return DotProduct(vecA, vecB);

                default:
                    return CosineSimilarity(vecA, vecB);
            }
        }

        private double CosineSimilarity(float[] vecA, float[] vecB)
        {
            float dot = 0;
            float normA = 0;
            float normB = 0;

            for (int i = 0; i < vecA.Length; i++)
            {
                dot += vecA[i] * vecB[i];
                normA += vecA[i] * vecA[i];
                normB += vecB[i] * vecB[i];
            }

            if (normA == 0 || normB == 0) return 0;
            return dot / (Math.Sqrt(normA) * Math.Sqrt(normB));
        }

        private double EuclideanDistance(float[] vecA, float[] vecB)
        {
            float sumSq = 0;
            for (int i = 0; i < vecA.Length; i++)
            {
                float diff = vecA[i] - vecB[i];
                sumSq += diff * diff;
            }
            return Math.Sqrt(sumSq);
        }

        private double ManhattanDistance(float[] vecA, float[] vecB)
        {
            float sum = 0;
            for (int i = 0; i < vecA.Length; i++)
            {
                sum += Math.Abs(vecA[i] - vecB[i]);
            }
            return sum;
        }

        private double DotProduct(float[] vecA, float[] vecB)
        {
            float dot = 0;
            for (int i = 0; i < vecA.Length; i++)
            {
                dot += vecA[i] * vecB[i];
            }
            return dot;
        }
    }

    public class ValesRecord
    {
        public string Id { get; set; } = string.Empty;
        public float[] Embedding { get; set; } = Array.Empty<float>();
        public string Payload { get; set; } = string.Empty;
        public DateTime Timestamp { get; set; }
    }

    public class ValesSearchResult
    {
        public ValesRecord Record { get; set; } = new();
        public double Score { get; set; }
    }

    public enum DistanceMetric
    {
        Cosine,
        Euclidean,
        Manhattan,
        DotProduct
    }
}
