using MongoDB.Driver;

namespace Data;

public class MongoDataController
{
    IMongoClient client;
    string databaseName;
    string collectionName;
    IMongoDatabase _database;
    public MongoDataController()
    {
        
    }

    public MongoDataController(string connectionString, string _databaseName, string _collectionName) // Updated constructor
    {
        var settings = MongoClientSettings.FromConnectionString(connectionString);
        settings.ServerSelectionTimeout = TimeSpan.FromMilliseconds(500);
        this.client = new MongoClient(settings);
        this.databaseName = _databaseName;
        this.collectionName = _collectionName;
        GetOrCreateDatabase();
    }

    public IMongoDatabase GetDatabase()
    {
        return _database;
    }

    public void GetOrCreateDatabase()
    {
        try
        {
            _database = client.GetDatabase(databaseName);
            var collectionList = _database.ListCollectionNames().ToList();
            // Use the stored collectionName to create the collection
            if (collectionList.Count <= 0) _database.CreateCollection(collectionName); 
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[MongoDataController] Aviso: MongoDB inacessível ({ex.Message}).");
        }
    }
}