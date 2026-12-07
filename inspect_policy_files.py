
import os

policy_folder = "data/policies"

output_folder = "reports"
os.makedirs(output_folder, exist_ok=True)

output_file = os.path.join(
    output_folder,
    "all_policy_contents.txt"
)

with open(output_file, "w", encoding="utf-8") as output:
    for filename in sorted(os.listdir(policy_folder)):
        filepath = os.path.join(policy_folder, filename)

        if os.path.isfile(filepath):
            output.write("\n" + "=" * 60 + "\n")
            output.write(f"POLICY: {filename}\n")
            output.write("=" * 60 + "\n")

            with open(filepath, "r", encoding="utf-8") as file:
                output.write(file.read())
                output.write("\n")

print("All policy documents combined successfully!")
print("Saved at:", output_file)
