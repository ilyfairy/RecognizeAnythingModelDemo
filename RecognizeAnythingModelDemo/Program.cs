
RamTagger ram = new("model.onnx", "ram_tag_list.txt", "ram_tag_list_threshold.txt");

Console.WriteLine("RAM 图像标签识别工具");
Console.WriteLine("请输入图片路径，按 Ctrl+C 退出");
Console.WriteLine();

while (true)
{
    Console.Write(">>> ");
    string? input = Console.ReadLine();
    if (string.IsNullOrWhiteSpace(input))
        continue;

    try
    {
        var tags = await ram.GetTagsAsync(input);
        if (tags.Count == 0)
        {
            Console.WriteLine("未找到任何标签");
        }
        else
        {
            Console.WriteLine($"\n找到 {tags.Count} 个标签:");
            foreach (var tag in tags)
            {
                Console.WriteLine($"  {tag.Key}: {tag.Value:F3}");
            }
            Console.WriteLine();
        }
    }
    catch (Exception ex)
    {
        Console.WriteLine($"错误: {ex.Message}\n");
    }
}
