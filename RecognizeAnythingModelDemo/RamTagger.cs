using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using SixLabors.ImageSharp;
using SixLabors.ImageSharp.PixelFormats;
using SixLabors.ImageSharp.Processing;

/// <summary>
/// https://github.com/xinyu1205/recognize-anything <br/>
/// https://huggingface.co/xinyu1205/recognize_anything_model
/// </summary>
public class RamTagger : IDisposable
{
    private readonly InferenceSession _session;
    private readonly string[] _labels;
    private readonly float[]? _thresholds; // 每类阈值
    private const int ImageSize = 384;

    // 与 Python 一致的 ImageNet 归一化参数
    private static readonly float[] Mean = [0.485f, 0.456f, 0.406f];
    private static readonly float[] Std = [0.229f, 0.224f, 0.225f];

    public RamTagger(string onnxModelPath, string labelsPath, string thresholdPath)
    {
        // 1. 初始化：加载 ONNX 模型、标签列表、每类阈值
        _session = new InferenceSession(onnxModelPath);
        _labels = File.ReadAllLines(labelsPath);

        if (_labels.Length != 4585)
        {
            throw new Exception("应包含 4585 个标签");
        }

        // 先在 labels 同目录找阈值文件
        var labelsDir = Path.GetDirectoryName(labelsPath) ?? AppContext.BaseDirectory;

        _thresholds = File.ReadLines(thresholdPath)
                  .Where(l => !string.IsNullOrWhiteSpace(l))
                  .Select(float.Parse)
                  .ToArray();

        if (_thresholds.Length != 4585)
        {
            throw new Exception("阈值文件应包含 4585 项");
        }
    }

    public async Task<IReadOnlyList<KeyValuePair<string, float>>> GetTagsAsync(string imagePath, float confidenceThreshold = 0.5f)
    {
        using var fileStream = new FileStream(imagePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
        return await GetTagsAsync(fileStream, confidenceThreshold);
    }

    public async Task<IReadOnlyList<KeyValuePair<string, float>>> GetTagsAsync(Stream imageStream, float confidenceThreshold = 0.5f)
    {
        // 图像预处理（对齐 Python：拉伸到 384x384，双线性；RGB 通道；ImageNet 均值方差归一化）
        var inputTensor = await PreprocessImageAsync(imageStream);

        using var results = await Task.Run(() =>
        {
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("image", inputTensor)
            };
            return _session.Run(inputs);
        });

        // 输出后处理（对齐 Python：对 logits 做 sigmoid，再与"每类阈值"比较）
        var outputTensor = results.First().AsTensor<float>();
        return PostprocessOutput(outputTensor.ToArray(), confidenceThreshold);
    }

    
    private async Task<DenseTensor<float>> PreprocessImageAsync(Stream imageStream)
    {
        // 使用 ImageSharp 加载和处理图像
        using var image = await Image.LoadAsync<Rgb24>(imageStream);

        // 对齐 Python：直接“拉伸”到 384x384（非裁剪）
        image.Mutate(x => x.Resize(ImageSize, ImageSize, KnownResamplers.Triangle));

        // 创建一个用于存放模型输入的张量
        // 形状为 (batch_size, channels, height, width)
        var tensor = new DenseTensor<float>(new[] { 1, 3, ImageSize, ImageSize });

        image.ProcessPixelRows(accessor =>
        {
            for (int y = 0; y < accessor.Height; y++)
            {
                Span<Rgb24> pixelRow = accessor.GetRowSpan(y);
                for (int x = 0; x < accessor.Width; x++)
                {
                    // 归一化到 [0,1]
                    float r = pixelRow[x].R / 255.0f;
                    float g = pixelRow[x].G / 255.0f;
                    float b = pixelRow[x].B / 255.0f;

                    // ImageNet 均值方差标准化（与 Python get_transform 一致）
                    tensor[0, 0, y, x] = (r - Mean[0]) / Std[0]; // R
                    tensor[0, 1, y, x] = (g - Mean[1]) / Std[1]; // G
                    tensor[0, 2, y, x] = (b - Mean[2]) / Std[2]; // B
                }
            }
        });

        return tensor;
    }

    private List<KeyValuePair<string, float>> PostprocessOutput(ReadOnlySpan<float> outputSpan, float fallbackThreshold)
    {
        var results = new List<KeyValuePair<string, float>>();

        for (int i = 0; i < outputSpan.Length; i++)
        {
            float prob = Sigmoid(outputSpan[i]);

            // 优先使用每类阈值;无则使用回退阈值
            float th = fallbackThreshold;
            if (_thresholds != null && i < _thresholds.Length && _thresholds[i] > 0f)
                th = _thresholds[i];

            if (prob >= th && i < _labels.Length)
            {
                results.Add(new KeyValuePair<string, float>(_labels[i], prob));
            }
        }

        // 按置信度降序排列
        return results.OrderByDescending(kvp => kvp.Value).ToList();

        static float Sigmoid(float x) => 1.0f / (1.0f + MathF.Exp(-x));
    }

    public void Dispose() => _session?.Dispose();
}
