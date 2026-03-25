using System;
using System.IO;
using System.Net;
using System.Threading.Tasks;

namespace TurboQuant.Benchmarks;

public class Sift1M
{
    private const string DatasetUrl = "ftp://ftp.irisa.fr/local/texmex/corpus/siftsmall.tar.gz";

    public static void DownloadAndExtract(string targetDir)
    {
        if (File.Exists(Path.Combine(targetDir, "siftsmall", "siftsmall_base.fvecs")))
        {
            return;
        }

        Directory.CreateDirectory(targetDir);
        string tarFile = Path.Combine(targetDir, "siftsmall.tar.gz");

        if (!File.Exists(tarFile))
        {
            Console.WriteLine($"Downloading SIFT dataset from {DatasetUrl}...");
            try
            {
#pragma warning disable SYSLIB0014
                var request = WebRequest.Create(DatasetUrl);
                request.Method = WebRequestMethods.Ftp.DownloadFile;
                using var response = request.GetResponse();
                using var responseStream = response.GetResponseStream();
                using var fileStream = File.Create(tarFile);
                responseStream.CopyTo(fileStream);
#pragma warning restore SYSLIB0014
                Console.WriteLine("Downloaded successfully.");
            }
            catch (Exception ex)
            {
                Console.WriteLine($"Failed to download: {ex.Message}");
            }
        }
    }

    public static float[][] GenerateMockData(int count = 10000, int dim = 128, int seed = 42)
    {
        var random = new Random(seed);
        float[][] data = new float[count][];
        for (int i = 0; i < count; i++)
        {
            data[i] = new float[dim];
            for (int j = 0; j < dim; j++)
            {
                data[i][j] = (float)random.NextDouble();
            }
        }
        return data;
    }
}
